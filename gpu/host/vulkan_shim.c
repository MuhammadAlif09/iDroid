// SPDX-License-Identifier: GPL-3.0-or-later

// libidroid_vulkan.so: the Vulkan loader of a gpu-host given --driver DIR (gpu-host.cpp,
// use_driver), where the device's own driver is below metal2vulkan's floor (Adreno 740's
// Qualcomm driver has no shaderInt64) and DIR holds one that is not (Mesa's Turnip).
//
// Its soname is libvulkan.so.1, the first name metal2vulkan's runtime opens the loader by, so
// once gpu-host has loaded it (and the library's compile helpers have it preloaded, LD_PRELOAD)
// it is the loader the runtime finds. Its one function, vkGetInstanceProcAddr, opens at its first
// call the system's own loader through libadrenotools, which has that loader take the driver in
// IDROID_VULKAN_DRIVER_DIR (libvulkan_freedreno.so, or IDROID_VULKAN_DRIVER_NAME) in place of the
// vendor's, with its hooks from IDROID_VULKAN_HOOK_DIR (the package's native library directory),
// and hands every call to it. The system's loader stays the one that presents: Android's
// swapchain is the loader's, over the driver's VK_ANDROID_native_buffer. Where adrenotools opens
// nothing, the system's loader with the vendor's driver, as without --driver.
//
// Where IDROID_VULKAN_ADAPT is set (gpu-host --adapt), the loader's functions are answered
// through vulkan_adapt.c, which shows a Vulkan 1.1 or 1.2 driver to the runtime as a 1.3 one.
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include <unistd.h>

#include <adrenotools/driver.h>

#include "vulkan_adapt.h"

static PFN_vkGetInstanceProcAddr target;
static PFN_vkGetPhysicalDeviceProperties2 real_get_props2;
static PFN_vkCreateDevice real_create_device;
static PFN_vkEnumerateDeviceExtensionProperties real_enum_dev_exts;
static int require_panvk;
static pthread_once_t once = PTHREAD_ONCE_INIT;

#if defined(__LP64__)
typedef void* (*MapperGetInstanceFn)(void);
typedef int32_t (*MapperGetModifierFn)(void* instance, const void* handle, uint64_t* modifier);

static pthread_once_t gralloc_once = PTHREAD_ONCE_INIT;
static MapperGetModifierFn gralloc_get_modifier;
static MapperGetInstanceFn gralloc_get_instance;
static void** gralloc_instance_ptr;

static void init_gralloc_modifier(void) {
    void* libui = dlopen("libui.so", RTLD_NOW);
    if (!libui) libui = dlopen("/system/lib64/libui.so", RTLD_NOW);
    if (!libui) return;
    gralloc_get_modifier = (MapperGetModifierFn)dlsym(
        libui, "_ZN7android19GraphicBufferMapper22getPixelFormatModifierEPK13native_handlePm");
    gralloc_get_instance = (MapperGetInstanceFn)dlsym(
        libui, "_ZN7android9SingletonINS_19GraphicBufferMapperEE11getInstanceEv");
    gralloc_instance_ptr = (void**)dlsym(
        libui, "_ZN7android9SingletonINS_19GraphicBufferMapperEE9sInstanceE");
    if (!gralloc_get_modifier || (!gralloc_get_instance && !gralloc_instance_ptr)) {
        gralloc_get_modifier = NULL;
        gralloc_get_instance = NULL;
        gralloc_instance_ptr = NULL;
        dlclose(libui);
    }
}

static int query_gralloc_modifier(const void* handle, uint64_t* modifier) {
    if (!handle || !modifier) return -1;
    pthread_once(&gralloc_once, init_gralloc_modifier);
    if (!gralloc_get_modifier) return -1;
    void* inst = gralloc_get_instance ? gralloc_get_instance()
                                      : (gralloc_instance_ptr ? *gralloc_instance_ptr : NULL);
    if (!inst) return -1;
    return gralloc_get_modifier(inst, handle, modifier) == 0 ? 0 : -1;
}

__attribute__((constructor)) static void publish_gralloc_modifier(void) {
    char spec[64];
    snprintf(spec, sizeof spec, "%ld:%llx", (long)getpid(),
             (unsigned long long)(uintptr_t)&query_gralloc_modifier);
    setenv("MESA_ANDROID_GRALLOC_MODIFIER_FN", spec, 1);
}
#endif

static void open_loader(void) {
    const char* dir = getenv("IDROID_VULKAN_DRIVER_DIR");
    const char* hooks = getenv("IDROID_VULKAN_HOOK_DIR");
    const char* name = getenv("IDROID_VULKAN_DRIVER_NAME");
    if (!name) name = "libvulkan_freedreno.so";
    require_panvk = strcmp(name, "libvulkan_panfrost.so") == 0 ||
                    strcmp(name, "libvulkan_g77_p5r.so") == 0;
    void* loader = NULL;
    if (dir && hooks)
        loader = adrenotools_open_libvulkan(RTLD_NOW, ADRENOTOOLS_DRIVER_CUSTOM, NULL, hooks, dir,
                                            name, NULL, NULL);
    if (loader) {
        fprintf(stderr, "libidroid_vulkan: the driver %s%s\n", dir, name);
    } else {
        if (dir) fprintf(stderr, "libidroid_vulkan: no driver %s%s: the system's\n", dir, name);
        loader = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    }
    if (loader) target = (PFN_vkGetInstanceProcAddr)dlsym(loader, "vkGetInstanceProcAddr");
    if (target) target = vulkan_adapt(target);
}

// Mali Valhall PanVK advertises both VK_EXT_attachment_feedback_loop_layout and
// VK_EXT_rasterization_order_attachment_access while lacking native R32_SFLOAT
// color-attachment blending. Hiding the feedback-loop extensions keeps
// metal2vulkan-runtime on the ordered-subpass (own-inputs) path where
// VK_EXT_rasterization_order_attachment_access enables OrderedAdd for CoreAnimation's
// R32Float path shaders (path_rect_frag_lph / path_cubic_frag_lph) and wide-color blends.
static int hide_panvk_extension(const char* ext) {
    return strcmp(ext, "VK_EXT_attachment_feedback_loop_layout") == 0 ||
           strcmp(ext, "VK_EXT_attachment_feedback_loop_dynamic_state") == 0;
}

static VkResult VKAPI_CALL filter_panvk_device_extensions(VkPhysicalDevice phys,
                                                          const char* layer,
                                                          uint32_t* count,
                                                          VkExtensionProperties* props) {
    PFN_vkEnumerateDeviceExtensionProperties fn =
        __atomic_load_n(&real_enum_dev_exts, __ATOMIC_ACQUIRE);
    if (!fn) return VK_ERROR_INITIALIZATION_FAILED;
    if (!count || layer != NULL) return fn(phys, layer, count, props);
    uint32_t raw_count = 0;
    VkResult res = fn(phys, NULL, &raw_count, NULL);
    if (res != VK_SUCCESS) return res;
    if (raw_count == 0) {
        *count = 0;
        return VK_SUCCESS;
    }
    VkExtensionProperties* raw =
        (VkExtensionProperties*)malloc((size_t)raw_count * sizeof(*raw));
    if (!raw) return VK_ERROR_OUT_OF_HOST_MEMORY;
    res = fn(phys, NULL, &raw_count, raw);
    if (res != VK_SUCCESS && res != VK_INCOMPLETE) {
        free(raw);
        return res;
    }
    uint32_t kept = 0;
    for (uint32_t i = 0; i < raw_count; i++) {
        if (!hide_panvk_extension(raw[i].extensionName)) kept++;
    }
    static int logged_filter = 0;
    if (raw_count > kept && __atomic_exchange_n(&logged_filter, 1, __ATOMIC_RELAXED) == 0) {
        fprintf(stderr,
                "libidroid_vulkan: PanVK ordered-subpass mode (filtered %u feedback-loop ext(s))\n",
                raw_count - kept);
    }
    if (!props) {
        *count = kept;
        free(raw);
        return VK_SUCCESS;
    }
    uint32_t cap = *count;
    uint32_t copied = 0;
    for (uint32_t i = 0; i < raw_count && copied < cap; i++) {
        if (!hide_panvk_extension(raw[i].extensionName)) {
            props[copied++] = raw[i];
        }
    }
    *count = copied;
    free(raw);
    return copied < kept ? VK_INCOMPLETE : VK_SUCCESS;
}

// libadrenotools can silently fall back to the vendor driver if the custom driver fails to load.
// When PanVK was requested, refuse any other driver so a phone's stock driver never enters the
// small-floor PanVK path by mistake.
static VkResult VKAPI_CALL verify_panvk_create_device(VkPhysicalDevice phys,
                                                      const VkDeviceCreateInfo* info,
                                                      const VkAllocationCallbacks* alloc,
                                                      VkDevice* dev) {
    PFN_vkGetPhysicalDeviceProperties2 get_props2 =
        __atomic_load_n(&real_get_props2, __ATOMIC_ACQUIRE);
    PFN_vkCreateDevice create_device = __atomic_load_n(&real_create_device, __ATOMIC_ACQUIRE);
    if (!get_props2 || !create_device) return VK_ERROR_INCOMPATIBLE_DRIVER;
    VkPhysicalDeviceDriverProperties drv = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
    };
    VkPhysicalDeviceProperties2 props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &drv,
    };
    get_props2(phys, &props);
    if (drv.driverID != VK_DRIVER_ID_MESA_PANVK) {
        fprintf(stderr,
                "libidroid_vulkan: expected Mesa PanVK, got driverID %u (%s); refusing\n",
                (unsigned)drv.driverID, props.properties.deviceName);
        return VK_ERROR_INCOMPATIBLE_DRIVER;
    }
    return create_device(phys, info, alloc, dev);
}

__attribute__((visibility("default"))) PFN_vkVoidFunction VKAPI_CALL
vkGetInstanceProcAddr(VkInstance instance, const char* name) {
    pthread_once(&once, open_loader);
    if (!target) return NULL;
    PFN_vkVoidFunction fn = target(instance, name);
    if (require_panvk && fn && name) {
        if (strcmp(name, "vkEnumerateDeviceExtensionProperties") == 0) {
            __atomic_store_n(&real_enum_dev_exts, (PFN_vkEnumerateDeviceExtensionProperties)fn,
                             __ATOMIC_RELEASE);
            return (PFN_vkVoidFunction)filter_panvk_device_extensions;
        }
        if (strcmp(name, "vkCreateDevice") == 0) {
            __atomic_store_n(&real_create_device, (PFN_vkCreateDevice)fn, __ATOMIC_RELEASE);
            __atomic_store_n(
                &real_get_props2,
                (PFN_vkGetPhysicalDeviceProperties2)target(instance,
                                                           "vkGetPhysicalDeviceProperties2"),
                __ATOMIC_RELEASE);
            return (PFN_vkVoidFunction)verify_panvk_create_device;
        }
    }
    return fn;
}
