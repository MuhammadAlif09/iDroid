// SPDX-License-Identifier: GPL-3.0-or-later

// libvkshim.so: fallback LD_PRELOAD Vulkan shim for custom Mesa PanVK ICDs
// (such as libvulkan_g77_p5r.so) when libadrenotools cannot hook the vendor HAL.
//
// Intercepts dlopen("libvulkan.so" / "libvulkan.so.1"), loads the ICD named by
// IDROID_VK_DRIVER via RTLD_NEXT dlopen, negotiates loader/ICD interface v5,
// forwards vkGetInstanceProcAddr to vk_icdGetInstanceProcAddr, and stubs
// vkEnumerateInstanceLayerProperties (count 0, VK_SUCCESS). Falls back cleanly
// to the system libvulkan.so if IDROID_VK_DRIVER is unset or fails to load.

#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void (*vk_void_fn_t)(void);
typedef vk_void_fn_t (*vk_gipa_fn_t)(void *instance, const char *pName);
typedef int32_t (*vk_icd_negotiate_fn_t)(uint32_t *pSupportedVersion);
typedef void *(*dlopen_fn_t)(const char *filename, int flags);

static const int32_t VK_SUCCESS_VAL = 0;

static pthread_once_t g_dlopen_once = PTHREAD_ONCE_INIT;
static dlopen_fn_t g_real_dlopen = NULL;

static pthread_once_t g_init_once = PTHREAD_ONCE_INIT;
static void *g_icd_handle = NULL;
static vk_gipa_fn_t g_icd_gipa = NULL;
static void *g_sys_handle = NULL;
static vk_gipa_fn_t g_sys_gipa = NULL;
static int g_using_icd = 0;

static __thread int g_in_init = 0;

static void resolve_real_dlopen_once(void) {
    g_real_dlopen = (dlopen_fn_t)dlsym(RTLD_NEXT, "dlopen");
}

static dlopen_fn_t get_real_dlopen(void) {
    pthread_once(&g_dlopen_once, resolve_real_dlopen_once);
    return g_real_dlopen;
}

static int is_vulkan_loader(const char *path) {
    if (!path) return 0;
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    return strcmp(base, "libvulkan.so") == 0 || strcmp(base, "libvulkan.so.1") == 0;
}

static void init_driver_once(void) {
    dlopen_fn_t real_dlopen = get_real_dlopen();
    if (!real_dlopen) {
        fprintf(stderr, "vkshim: dlsym(RTLD_NEXT, \"dlopen\") failed\n");
        return;
    }

    g_in_init = 1;

    const char *drv_path = getenv("IDROID_VK_DRIVER");
    if (drv_path && drv_path[0] != '\0') {
        void *drv = real_dlopen(drv_path, RTLD_NOW | RTLD_LOCAL);
        if (!drv) {
            const char *err = dlerror();
            fprintf(stderr, "vkshim: failed to load %s: %s\n", drv_path, err ? err : "unknown error");
        } else {
            int ok = 1;
            vk_icd_negotiate_fn_t negotiate =
                (vk_icd_negotiate_fn_t)dlsym(drv, "vk_icdNegotiateLoaderICDInterfaceVersion");
            if (negotiate) {
                uint32_t version = 5;
                int32_t res = negotiate(&version);
                fprintf(stderr, "vkshim: negotiated ICD interface v%u (result %d)\n", version, res);
                if (res != VK_SUCCESS_VAL) {
                    fprintf(stderr, "vkshim: ICD interface negotiation failed (%d)\n", res);
                    ok = 0;
                }
            } else {
                fprintf(stderr, "vkshim: %s has no vk_icdNegotiateLoaderICDInterfaceVersion\n", drv_path);
            }

            if (ok) {
                vk_gipa_fn_t gipa = (vk_gipa_fn_t)dlsym(drv, "vk_icdGetInstanceProcAddr");
                if (!gipa) {
                    gipa = (vk_gipa_fn_t)dlsym(drv, "vkGetInstanceProcAddr");
                }
                if (gipa) {
                    g_icd_handle = drv;
                    g_icd_gipa = gipa;
                    g_using_icd = 1;
                    fprintf(stderr, "vkshim: loaded ICD %s\n", drv_path);
                } else {
                    fprintf(stderr, "vkshim: %s missing vk_icdGetInstanceProcAddr\n", drv_path);
                    ok = 0;
                }
            }

            if (!ok) {
                dlclose(drv);
            }
        }
    } else {
        fprintf(stderr, "vkshim: IDROID_VK_DRIVER is not set\n");
    }

    if (!g_using_icd) {
        fprintf(stderr, "vkshim: falling back to system libvulkan.so\n");
        g_sys_handle = real_dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (!g_sys_handle) {
            g_sys_handle = real_dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        }
        if (g_sys_handle) {
            g_sys_gipa = (vk_gipa_fn_t)dlsym(g_sys_handle, "vkGetInstanceProcAddr");
        } else {
            const char *err = dlerror();
            fprintf(stderr, "vkshim: failed to load system libvulkan.so: %s\n",
                    err ? err : "unknown error");
        }
    }

    g_in_init = 0;
}

static void ensure_initialized(void) {
    pthread_once(&g_init_once, init_driver_once);
}

__attribute__((visibility("default")))
int32_t vkEnumerateInstanceLayerProperties(uint32_t *pPropertyCount, void *pProperties) {
    (void)pProperties;
    if (pPropertyCount) {
        *pPropertyCount = 0;
    }
    return VK_SUCCESS_VAL;
}

__attribute__((visibility("default")))
vk_void_fn_t vkGetInstanceProcAddr(void *instance, const char *pName) {
    ensure_initialized();
    if (!pName) return NULL;
    if (g_using_icd && g_icd_gipa) {
        if (strcmp(pName, "vkGetInstanceProcAddr") == 0) {
            return (vk_void_fn_t)vkGetInstanceProcAddr;
        }
        if (strcmp(pName, "vkEnumerateInstanceLayerProperties") == 0) {
            return (vk_void_fn_t)vkEnumerateInstanceLayerProperties;
        }
        return g_icd_gipa(instance, pName);
    }
    if (g_sys_gipa) {
        return g_sys_gipa(instance, pName);
    }
    return NULL;
}

static void *open_self_shim(dlopen_fn_t real_dlopen, int flags) {
    const char *shim = getenv("IDROID_VK_SHIM");
    if (!shim || shim[0] == '\0') {
        Dl_info info;
        if (dladdr((const void *)(uintptr_t)&vkGetInstanceProcAddr, &info) && info.dli_fname) {
            shim = info.dli_fname;
        }
    }
    if (!shim || shim[0] == '\0') return NULL;
#ifdef RTLD_NOLOAD
    void *h = real_dlopen(shim, RTLD_NOW | RTLD_NOLOAD);
    if (h) return h;
#endif
    return real_dlopen(shim, flags);
}

__attribute__((visibility("default")))
void *dlopen(const char *filename, int flags) {
    dlopen_fn_t real_dlopen = get_real_dlopen();
    if (!real_dlopen) return NULL;

    if (!g_in_init && is_vulkan_loader(filename)) {
        ensure_initialized();
        if (g_using_icd) {
            g_in_init = 1;
            void *self = open_self_shim(real_dlopen, flags);
            g_in_init = 0;
            if (self) {
                fprintf(stderr, "vkshim: intercepted dlopen(\"%s\") -> shim\n", filename);
                return self;
            }
            fprintf(stderr, "vkshim: failed to open shim handle, falling back to system libvulkan.so\n");
        }
        void *sys = real_dlopen(filename, flags);
        if (!sys && strcmp(filename, "libvulkan.so") != 0) {
            sys = real_dlopen("libvulkan.so", flags);
        }
        return sys;
    }

    return real_dlopen(filename, flags);
}
