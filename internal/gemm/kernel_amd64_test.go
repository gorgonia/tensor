//go:build !noasm

package gemm

import (
	"testing"

	"golang.org/x/sys/cpu"
)

// boundsTests has TestKernelBounds if there is one for this operating system.
var boundsTests []func(*testing.T)

// The tests of the kernel run with each of the instruction sets that this processor has.
func TestKernels(t *testing.T) {
	defer func(before bool) { useAVX2 = before }(useAVX2)
	for _, avx2 := range []bool{false, true} {
		name := "SSE2"
		if avx2 {
			name = "AVX2"
		}
		t.Run(name, func(t *testing.T) {
			if avx2 && !(cpu.X86.HasAVX2 && cpu.X86.HasFMA) {
				t.Skip("this processor does not have AVX2 and FMA")
			}
			useAVX2 = avx2
			for _, test := range boundsTests {
				t.Run("Bounds", test)
			}
			t.Run("MultiplyPanels", TestMultiplyPanels)
			t.Run("Sgemm", TestSgemm_dispatch)
		})
	}
}
