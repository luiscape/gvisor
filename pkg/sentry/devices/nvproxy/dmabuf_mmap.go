// Copyright 2026 The gVisor Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package nvproxy

import (
	"gvisor.dev/gvisor/pkg/context"
	"gvisor.dev/gvisor/pkg/hostarch"
	"gvisor.dev/gvisor/pkg/sentry/devices/nvproxy/nvconf"
	"gvisor.dev/gvisor/pkg/sentry/memmap"
	"gvisor.dev/gvisor/pkg/sentry/vfs"
)

// dmaBufMmapDontForkVersion is the first driver version whose dma-buf mmap
// handler (kernel-open/nvidia/nv-dmabuf.c:nv_dma_buf_mmap()) sets VM_DONTCOPY
// on the mapping, so that children do not inherit it across fork.
var dmaBufMmapDontForkVersion = nvconf.NewDriverVersion(615, 71, 9)

// dmaBufMmapDontFork returns true if mappings of dma-bufs exported by driver
// version v are not inherited across fork.
func dmaBufMmapDontFork(v nvconf.DriverVersion) bool {
	// IsGreaterThan returns true if the versions are equal.
	return v.IsGreaterThan(dmaBufMmapDontForkVersion)
}

// ConfigureMMap implements vfs.FileDescriptionImpl.ConfigureMMap.
func (fd *dmaBufFDWrapper) ConfigureMMap(ctx context.Context, opts *memmap.MMapOpts) error {
	opts.DontFork = fd.dontFork
	// The host driver decides whether the dma-buf may be mapped (e.g. based on
	// the export's AllowMmap field) and checks the mapped range against the
	// dma-buf size. Populating eagerly makes these checks fail mmap(2).
	return vfs.GenericProxyDeviceConfigureMMap(&fd.vfsfd, fd, opts)
}

// Translate implements memmap.Mappable.Translate.
func (fd *dmaBufFDWrapper) Translate(ctx context.Context, required, optional memmap.MappableRange, at hostarch.AccessType) ([]memmap.Translation, error) {
	return []memmap.Translation{
		{
			Source: optional,
			File:   &fd.memmapFile,
			Offset: optional.Start,
			Perms:  hostarch.AnyAccess,
		},
	}, nil
}
