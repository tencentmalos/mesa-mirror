/* SPDX-License-Identifier: MIT */
#pragma once
#include "turnip_scope_readback.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef uint32_t (VKAPI_PTR *tu_pil_monitor_batch)(VkDevice, uint32_t, struct tu_scope_monitor **);
typedef PFN_vkVoidFunction (VKAPI_PTR *tu_pil_get_proc)(uint32_t);
typedef uint32_t (VKAPI_PTR *tu_pil_get_result_data)(struct tu_scope_monitor *, size_t *, void *);
/* Legacy private raw reader. The SDK-facing entry point only accepts LOPC slots. */
PFN_vkVoidFunction tu_pil_resolve_readback(uint32_t function_id);
uint32_t VKAPI_CALL tu_pil_get_v33(struct tu_scope_monitor *monitor, size_t *bytes, void *dst);

/* Private Turnip diagnostic interface. Every monitor and completion object
 * stays with the ICD that owns the VkDevice. Bump the version on ABI changes. */
struct tu_pil_readback_api {
   struct tu_scope_submission *(*prepare)(struct tu_scope_monitor *, const struct tu_scope_storage *);
   VkResult (*record_copy)(struct tu_scope_monitor *, struct tu_scope_submission *, VkCommandBuffer,
                           VkBuffer, VkDeviceSize, VkDeviceSize);
   VkResult (*commit)(struct tu_scope_monitor *, struct tu_scope_submission *);
   VkResult (*cancel)(struct tu_scope_monitor *, struct tu_scope_submission *);
   /* Driver supplies the descriptors from the current device leases. The caller
    * supplies only the locations and sizes of the submission's staged streams. */
   struct tu_scope_submission *(*prepare_lopc)(VkDevice, struct tu_scope_monitor *,
                                               const struct tu_scope_storage *, const struct tu_lopc_layout *);
   VkResult (*read_v33)(struct tu_scope_monitor *, size_t *, void *);
};
#define TU_PIL_READBACK_API_VERSION 3u
typedef const struct tu_pil_readback_api * (VKAPI_PTR *tu_get_pil_readback_api)(VkDevice, uint32_t);
#ifdef __cplusplus
}
#endif
