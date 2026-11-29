/* SPDX-License-Identifier: MIT */
#include "turnip_pil_resolver.h"

static uint32_t
translate_read_status(VkResult rc, size_t *bytes)
{
   switch (rc) {
   case VK_SUCCESS:
   case VK_NOT_READY:   /* A zero size means that there is nothing to collect. */
   case VK_INCOMPLETE:  /* Size in/out; retain the front slot for retry. */
      return 0;
   default:
      /* The layer also checks the size. Never publish stale bytes on error. */
      *bytes = 0;
      return 4;
   }
}

static uint32_t VKAPI_CALL
get_result(struct tu_scope_monitor *monitor, size_t *bytes, void *dst)
{
   if (!monitor || !bytes)
      return 5;
   return translate_read_status(tu_scope_read(monitor, bytes, dst), bytes);
}

uint32_t VKAPI_CALL
tu_pil_get_v33(struct tu_scope_monitor *monitor, size_t *bytes, void *dst)
{
   if (!monitor || !bytes)
      return 5;
   return translate_read_status(tu_scope_read_v33(monitor, bytes, dst), bytes);
}

PFN_vkVoidFunction
tu_pil_resolve_readback(uint32_t function_id)
{
   /* InitPiFunctions requests 88 for the slot used by CollectOneCmdMonitor. */
   return function_id == 88 ? (PFN_vkVoidFunction)get_result : NULL;
}
