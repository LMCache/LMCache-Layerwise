/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LMCACHE_LAYERWISE_GDRDRV_XPROC_H_
#define LMCACHE_LAYERWISE_GDRDRV_XPROC_H_

#include <linux/ioctl.h>
#include <linux/types.h>

#define GDRDRV_IOCTL 0xDA

typedef __u64 gdr_hnd_t;

struct GDRDRV_IOC_PIN_BUFFER_PARAMS {
    __u64 addr;
    __u64 size;
    __u64 p2p_token;
    __u32 va_space;
    gdr_hnd_t handle;
};

#define GDRDRV_IOC_PIN_BUFFER \
    _IOWR(GDRDRV_IOCTL, 1, struct GDRDRV_IOC_PIN_BUFFER_PARAMS)

struct GDRDRV_IOC_UNPIN_BUFFER_PARAMS {
    gdr_hnd_t handle;
};

#define GDRDRV_IOC_UNPIN_BUFFER \
    _IOWR(GDRDRV_IOCTL, 2, struct GDRDRV_IOC_UNPIN_BUFFER_PARAMS *)

struct GDRDRV_IOC_EXPORT_MR_PARAMS {
    gdr_hnd_t handle;
    __s32 export_fd;
    __u32 page_size;
    __u64 va;
    __u64 mapped_size;
};

#define GDRDRV_IOC_EXPORT_MR \
    _IOWR(GDRDRV_IOCTL, 9, struct GDRDRV_IOC_EXPORT_MR_PARAMS)

struct GDRDRV_IOC_GET_VERSION_PARAMS {
    __u32 gdrdrv_version;
    __u32 minimum_gdr_api_version;
};

#define GDRDRV_IOC_GET_VERSION \
    _IOWR(GDRDRV_IOCTL, 255, struct GDRDRV_IOC_GET_VERSION_PARAMS *)

#endif
