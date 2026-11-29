/* SPDX-License-Identifier: MIT */
#include "turnip_scope_readback.h"
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

struct tu_scope_submission {
   struct tu_scope_monitor *owner;
   VkBool32 committed;
   struct tu_scope_storage storage;
   struct tu_scope_submission *next;
   struct tu_lopc_layout lopc;
   struct tu_scope_native native;
   struct tu_pil_lane_descriptor lanes[];
};
struct tu_scope_monitor {
   struct tu_scope_dispatch vk;
   pthread_mutex_t lock;
   struct tu_scope_submission *first, *last;
};

struct tu_scope_monitor *
tu_scope_monitor_create(const struct tu_scope_dispatch *vk)
{
   if (!vk || !vk->device || !vk->copy_buffer || !vk->barrier || !vk->fence_status || !vk->wait_fences || !vk->invalidate ||
       !vk->unmap || !vk->destroy_buffer || !vk->free_memory || !vk->destroy_fence)
      return NULL;
   struct tu_scope_monitor *m = calloc(1, sizeof(*m));
   if (m && pthread_mutex_init(&m->lock, NULL)) {
      free(m);
      return NULL;
   }
   if (m)
      m->vk = *vk;
   return m;
}

VkBool32
tu_scope_monitor_uses_device(const struct tu_scope_monitor *m, VkDevice device)
{
   return m && m->vk.device == device;
}

/* Inspect the next completed execution under the same lock as v33 consumption.
 * Leave it in the FIFO until the SDK finishes the ordinary size/data read. */
VkResult
tu_scope_read_writer(struct tu_scope_monitor *m, struct tu_pil_writer_program *out)
{
   if (!m || !out)
      return VK_ERROR_INITIALIZATION_FAILED;
   pthread_mutex_lock(&m->lock);
   struct tu_scope_submission *slot = m->first;
   VkResult rc = VK_NOT_READY;
   if (slot && !slot->native.writer_info) {
      rc = VK_ERROR_FEATURE_NOT_PRESENT;
   } else if (slot) {
      rc = slot->native.completion(slot->native.object, VK_FALSE);
      if (rc == VK_SUCCESS)
         rc = slot->native.writer_info(slot->native.object, out);
   }
   pthread_mutex_unlock(&m->lock);
   return rc;
}

static struct tu_scope_submission *
prepare(struct tu_scope_monitor *m, const struct tu_scope_storage *s, size_t extra,
        const struct tu_scope_native *native)
{
   if (!m || !s || (!native && (!s->buffer || !s->memory || !s->fence)) ||
       !s->mapping || !s->size || s->size > s->allocation_size)
      return NULL;
   if (extra > SIZE_MAX - sizeof(struct tu_scope_submission))
      return NULL;
   struct tu_scope_submission *slot = calloc(1, sizeof(*slot) + extra);
   if (slot) {
      slot->owner = m;
      slot->storage = *s;
      if (native)
         slot->native = *native;
   }
   return slot;
}

struct tu_scope_submission *
tu_scope_prepare(struct tu_scope_monitor *m, const struct tu_scope_storage *s)
{
   return prepare(m, s, 0, NULL);
}

enum { lopc_record_bytes = 16, lopc_metadata_bytes = 96, marker_bytes = 48 };

static VkBool32
fits(size_t offset, uint64_t length, size_t size)
{
   return (offset & 3) == 0 && offset <= size && length <= size - offset;
}

VkBool32
tu_scope_lopc_layout_fits(const struct tu_lopc_layout *layout, size_t size)
{
   if (!layout || !layout->lane_count || !layout->lanes ||
       !layout->stream_count || layout->stream_count > 2 ||
       !fits(layout->metadata_offset, lopc_metadata_bytes, size))
      return VK_FALSE;
   uint64_t max_result = 16 + (uint64_t)layout->lane_count * 16 +
                         layout->stream_count * lopc_metadata_bytes +
                         (layout->append_marker ? marker_bytes : 0);
   for (unsigned i = 0; i < layout->stream_count; ++i) {
      const struct tu_lopc_stream *stream = &layout->streams[i];
      uint64_t bytes = (uint64_t)stream->capacity_records * lopc_record_bytes;
      if (!fits(stream->status_offset, 12, size) ||
          !fits(stream->payload_offset, bytes, size))
         return VK_FALSE;
      max_result += bytes;
   }
   return max_result <= UINT32_MAX;
}

static struct tu_scope_submission *
prepare_lopc(struct tu_scope_monitor *m, const struct tu_scope_storage *s,
             const struct tu_lopc_layout *layout, const struct tu_scope_native *native)
{
   if (!s || !tu_scope_lopc_layout_fits(layout, s->size))
      return NULL;
   size_t lane_bytes = layout->lane_count * sizeof(*layout->lanes);
   struct tu_scope_submission *slot = prepare(m, s, lane_bytes, native);
   if (slot) {
      memcpy(slot->lanes, layout->lanes, lane_bytes);
      slot->lopc = *layout;
      slot->lopc.lanes = slot->lanes;
   }
   return slot;
}

struct tu_scope_submission *
tu_scope_prepare_lopc(struct tu_scope_monitor *m, const struct tu_scope_storage *s,
                      const struct tu_lopc_layout *layout)
{
   return prepare_lopc(m, s, layout, NULL);
}

struct tu_scope_submission *
tu_scope_prepare_native(struct tu_scope_monitor *m, const void *mapping, size_t size,
                        const struct tu_scope_native *native, const struct tu_lopc_layout *layout)
{
   if (!native || !native->object || !native->completion || !native->destroy)
      return NULL;
   const struct tu_scope_storage s = {.mapping = mapping, .size = size,
                                      .allocation_size = size, .coherent = VK_TRUE};
   return prepare_lopc(m, &s, layout, native);
}

VkResult
tu_scope_record_copy(struct tu_scope_monitor *m, struct tu_scope_submission *s, VkCommandBuffer cmd,
                     VkBuffer src, VkDeviceSize src_size, VkDeviceSize src_offset)
{
   if (!m || !s || s->owner != m || s->committed || s->native.object || !cmd || !src || src == s->storage.buffer || src_offset > src_size ||
       s->storage.size > src_size - src_offset || (src_offset & 3) || (s->storage.size & 3))
      return VK_ERROR_INITIALIZATION_FAILED;
   VkBufferMemoryBarrier dependency = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = src, .offset = src_offset, .size = s->storage.size,
   };
   m->vk.barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                 0, 0, NULL, 1, &dependency, 0, NULL);
   VkBufferCopy copy = { .srcOffset = src_offset, .dstOffset = 0, .size = s->storage.size };
   m->vk.copy_buffer(cmd, src, s->storage.buffer, 1, &copy);
   /* Order the copy before any later submission reuses the source range.
    * The host dependency below covers the separate, submit-private destination. */
   dependency.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
   dependency.dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
   VkBufferMemoryBarrier post[2] = {dependency, dependency};
   post[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
   post[1].dstAccessMask = VK_ACCESS_HOST_READ_BIT;
   post[1].buffer = s->storage.buffer;
   post[1].offset = 0;
   m->vk.barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                 0, 0, NULL, 2, post, 0, NULL);
   return VK_SUCCESS;
}

VkResult
tu_scope_commit(struct tu_scope_monitor *m, struct tu_scope_submission *s)
{
   if (!m || !s || s->owner != m)
      return VK_ERROR_INITIALIZATION_FAILED;
   pthread_mutex_lock(&m->lock);
   if (s->committed) {
      pthread_mutex_unlock(&m->lock);
      return VK_ERROR_INITIALIZATION_FAILED;
   }
   s->committed = VK_TRUE;
   if (m->last)
      m->last->next = s;
   else
      m->first = s;
   m->last = s;
   pthread_mutex_unlock(&m->lock);
   return VK_SUCCESS;
}

static void
release_slot(struct tu_scope_monitor *m, struct tu_scope_submission *s)
{
   if (s->native.object) {
      s->native.destroy(s->native.object);
      free(s);
      return;
   }
   const struct tu_scope_storage *b = &s->storage;
   m->vk.unmap(m->vk.device, b->memory);
   m->vk.destroy_buffer(m->vk.device, b->buffer, NULL);
   m->vk.free_memory(m->vk.device, b->memory, NULL);
   m->vk.destroy_fence(m->vk.device, b->fence, NULL);
   free(s);
}

static VkResult
completion(struct tu_scope_monitor *m, struct tu_scope_submission *s, VkBool32 wait)
{
   if (s->native.object)
      return s->native.completion(s->native.object, wait);
   if (wait)
      return m->vk.wait_fences(m->vk.device, 1, &s->storage.fence, VK_TRUE, UINT64_MAX);
   return m->vk.fence_status(m->vk.device, s->storage.fence);
}

VkResult
tu_scope_cancel(struct tu_scope_monitor *m, struct tu_scope_submission *s)
{
   if (!m || !s || s->owner != m || s->committed)
      return VK_ERROR_INITIALIZATION_FAILED;
   release_slot(m, s);
   return VK_SUCCESS;
}

static struct tu_scope_submission *
pop(struct tu_scope_monitor *m)
{
   struct tu_scope_submission *s = m->first;
   m->first = s->next;
   if (!m->first)
      m->last = NULL;
   return s;
}

static VkResult
make_visible(struct tu_scope_monitor *m, const struct tu_scope_storage *s)
{
   if (s->coherent)
      return VK_SUCCESS;
   VkMappedMemoryRange range = {
      .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
      .memory = s->memory, .offset = 0, .size = VK_WHOLE_SIZE,
   };
   return m->vk.invalidate(m->vk.device, 1, &range);
}

/* Called under the FIFO lock with a signalled fence and after invalidation. */
static VkResult
pack_v33(const struct tu_scope_submission *s, size_t capacity, size_t *size, uint8_t *dst)
{
   const struct tu_lopc_layout *l = &s->lopc;
   const uint8_t *data = s->storage.mapping;
   uint32_t stream_bytes[2];
   uint32_t bytes = 16 + 16 * l->lane_count + l->stream_count * lopc_metadata_bytes +
                    (l->append_marker ? marker_bytes : 0);
   for (unsigned i = 0; i < l->stream_count; ++i) {
      uint32_t n;
      memcpy(&n, data + l->streams[i].status_offset + 8, sizeof(n));
      if (n > l->streams[i].capacity_records)
         return VK_ERROR_UNKNOWN;
      stream_bytes[i] = n * lopc_record_bytes;
      bytes += stream_bytes[i];
   }
   *size = bytes;
   if (!dst)
      return VK_SUCCESS;
   if (capacity < bytes)
      return VK_INCOMPLETE;

   const uint32_t header[] = {bytes, 33, l->lane_count, 1};
   memcpy(dst, header, sizeof(header));
   dst += sizeof(header);
   for (uint32_t i = 0; i < l->lane_count; ++i) {
      const struct tu_pil_lane_descriptor *lane = &l->lanes[i];
      const uint32_t descriptor[] = {lane->group, lane->selector, lane->stream_id, 0};
      memcpy(dst, descriptor, sizeof(descriptor));
      dst += sizeof(descriptor);
   }
   for (unsigned i = 0; i < l->stream_count; ++i) {
      memcpy(dst, data + l->metadata_offset, lopc_metadata_bytes);
      if (i == 1) {
         const uint32_t second = 1;
         memcpy(dst + 16 * sizeof(uint32_t), &second, sizeof(second));
      }
      dst += lopc_metadata_bytes;
      memcpy(dst, data + l->streams[i].payload_offset, stream_bytes[i]);
      dst += stream_bytes[i];
      if (i == 0 && l->append_marker) {
         const uint32_t marker[12] = {5, 1};
         memcpy(dst, marker, sizeof(marker));
         dst += sizeof(marker);
      }
   }
   return VK_SUCCESS;
}

static VkResult
read_slot(struct tu_scope_monitor *m, size_t *size, void *dst, VkBool32 lopc)
{
   if (!m || !size)
      return VK_ERROR_INITIALIZATION_FAILED;
   /* On a size probe the caller need not initialize its output variable. */
   size_t capacity = dst ? *size : 0;
   *size = 0;
   pthread_mutex_lock(&m->lock);
   struct tu_scope_submission *s = m->first;
   VkResult rc = VK_NOT_READY;
   if (s && (s->lopc.stream_count != 0) == lopc)
      rc = completion(m, s, VK_FALSE);
   if (rc == VK_SUCCESS && s->native.prepare_read) {
      rc = s->native.prepare_read(s->native.object);
      if (rc != VK_SUCCESS)
         release_slot(m, pop(m));
   }
   if (rc == VK_SUCCESS) {
      const struct tu_scope_storage *b = &s->storage;
      if (lopc) {
         rc = make_visible(m, b);
         if (rc == VK_SUCCESS) {
            rc = pack_v33(s, capacity, size, dst);
            if (rc == VK_ERROR_UNKNOWN)
               release_slot(m, pop(m));
         }
      } else if (!dst || capacity < b->size) {
         *size = b->size;
         rc = dst ? VK_INCOMPLETE : VK_SUCCESS;
      } else {
         rc = make_visible(m, b);
         if (rc == VK_SUCCESS) {
            memcpy(dst, b->mapping, b->size);
            *size = b->size;
         }
      }
      if (rc == VK_SUCCESS && dst)
         release_slot(m, pop(m));
   }
   pthread_mutex_unlock(&m->lock);
   return rc;
}

VkResult
tu_scope_read(struct tu_scope_monitor *m, size_t *size, void *dst)
{
   return read_slot(m, size, dst, VK_FALSE);
}

VkResult
tu_scope_read_v33(struct tu_scope_monitor *m, size_t *size, void *dst)
{
   return read_slot(m, size, dst, VK_TRUE);
}

VkResult
tu_scope_monitor_destroy(struct tu_scope_monitor *m)
{
   if (!m)
      return VK_SUCCESS;
   VkResult rc = VK_SUCCESS;
   /* External lifetime synchronization: no other API calls once destroy starts. */
   while (m->first) {
      if (rc != VK_ERROR_DEVICE_LOST) {
         rc = completion(m, m->first, VK_TRUE);
         if (rc != VK_SUCCESS && rc != VK_ERROR_DEVICE_LOST)
            return rc;
      }
      release_slot(m, pop(m));
   }
   pthread_mutex_destroy(&m->lock);
   free(m);
   return rc;
}
