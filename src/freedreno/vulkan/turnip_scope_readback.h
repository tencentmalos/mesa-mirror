/* SPDX-License-Identifier: MIT */
#pragma once
#include <vulkan/vulkan.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct tu_pil_writer_program;
struct tu_scope_monitor;
struct tu_scope_submission;
/* Coherent storage owned by the driver, retired by the same kernel submission
 * as the copy. Success transfers the object. No Vulkan fence is borrowed. */
struct tu_scope_native {
   void *object;
   VkResult (*completion)(void *object, VkBool32 wait);
   void (*destroy)(void *object);
   VkResult (*writer_info)(void *object, struct tu_pil_writer_program *program);
   /* Only invoked on a retired submission, never required to destroy it. */
   VkResult (*prepare_read)(void *object);
};

struct tu_pil_lane_descriptor {
   uint32_t group, selector, stream_id;
};

/* Byte offsets refer to a single submission-private copy of the monitor.
 * status_offset addresses the start of a GPU status block (count at +8).
 * capacity_records is the size of the payload allocation in 16-byte records. */
struct tu_lopc_stream {
   size_t status_offset, payload_offset;
   uint32_t capacity_records;
};
struct tu_lopc_layout {
   size_t metadata_offset; /* 96 bytes starting at byte 24 of the monitor control block. */
   uint32_t stream_count;
   struct tu_lopc_stream streams[2];
   uint32_t lane_count;
   const struct tu_pil_lane_descriptor *lanes;
   VkBool32 append_marker; /* A pending type 5/subtype 1 marker after stream zero. */
};

/* The device and all PFNs must belong to the same ICD. Only internal, dedicated
 * fences, buffers and staging memory created with default allocators may be transferred here.
 * All access to the device must outlive the monitor. */
struct tu_scope_dispatch {
   VkDevice device;
   PFN_vkCmdCopyBuffer copy_buffer;
   PFN_vkCmdPipelineBarrier barrier;
   PFN_vkGetFenceStatus fence_status;
   PFN_vkWaitForFences wait_fences;
   PFN_vkInvalidateMappedMemoryRanges invalidate;
   PFN_vkUnmapMemory unmap;
   PFN_vkDestroyBuffer destroy_buffer;
   PFN_vkFreeMemory free_memory;
   PFN_vkDestroyFence destroy_fence;
};

struct tu_scope_storage {
   VkBuffer buffer;
   VkDeviceMemory memory;
   VkFence fence;
   const void *mapping; /* Whole allocation mapped from offset zero. */
   size_t allocation_size;
   size_t size;         /* Number of valid scope bytes at mapping[0]. */
   VkBool32 coherent;
};

struct tu_scope_monitor *tu_scope_monitor_create(const struct tu_scope_dispatch *dispatch);
VkResult tu_scope_read_writer(struct tu_scope_monitor *monitor, struct tu_pil_writer_program *program);
VkBool32 tu_scope_monitor_uses_device(const struct tu_scope_monitor *monitor, VkDevice device);
/* Prepare before queue submission. Success transfers the storage to this slot.
 * Commit after a successful submit under the queue's existing submission lock.
 * Only the submitter may access its prepared slot. On successful commit or
 * cancellation relinquish the pointer. Neither operation allocates. */
struct tu_scope_submission *tu_scope_prepare(struct tu_scope_monitor *monitor,
                                             const struct tu_scope_storage *storage);
struct tu_scope_submission *tu_scope_prepare_lopc(struct tu_scope_monitor *monitor,
                                                  const struct tu_scope_storage *storage,
                                                  const struct tu_lopc_layout *layout);
VkBool32 tu_scope_lopc_layout_fits(const struct tu_lopc_layout *layout, size_t size);
struct tu_scope_submission *tu_scope_prepare_native(struct tu_scope_monitor *monitor,
                                                    const void *mapping, size_t size,
                                                    const struct tu_scope_native *native,
                                                    const struct tu_lopc_layout *layout);
/* Append outside the render pass, after the producer on the same queue. src
 * contains scope bytes and needs TRANSFER_SRC usage. The slot needs TRANSFER_DST.
 * Use one source range per queue or synchronize all cross-queue use externally.
 * Tie the private fence to the postamble while preserving the client fence and
 * semaphore behavior. GPU writes must participate in Vulkan dependencies. */
VkResult tu_scope_record_copy(struct tu_scope_monitor *monitor, struct tu_scope_submission *slot,
                              VkCommandBuffer cmd, VkBuffer src, VkDeviceSize src_size,
                              VkDeviceSize src_offset);
VkResult tu_scope_commit(struct tu_scope_monitor *monitor, struct tu_scope_submission *slot);
VkResult tu_scope_cancel(struct tu_scope_monitor *monitor, struct tu_scope_submission *slot);

/* A successful size probe does not consume the result. A copy consumes exactly
 * one ready submission. VK_INCOMPLETE returns the required size without a copy.
 * VK_NOT_READY returns a zero size. The SDK serializes the pair for a monitor. */
VkResult tu_scope_read(struct tu_scope_monitor *monitor, size_t *size, void *destination);
/* Returns only typed LOPC submissions. A malformed completed status count
 * consumes that submission and returns an error, so later results can be read. */
VkResult tu_scope_read_v33(struct tu_scope_monitor *monitor, size_t *size, void *destination);

/* Call after the last client releases this monitor and all prepared slots have
 * been committed/cancelled. A wait failure retains the pending slot for retry.
 * VK_ERROR_DEVICE_LOST destroys the monitor and its remaining resources. */
VkResult tu_scope_monitor_destroy(struct tu_scope_monitor *monitor);

#ifdef __cplusplus
}
#endif
