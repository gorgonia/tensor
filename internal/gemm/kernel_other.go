//go:build (!arm64 && !amd64) || noasm

package gemm

import "unsafe"

// hasKernel is true if there is a kernel in assembly. The one in this file is only there to test the code around it.
const hasKernel = false

// kernel adds the product of a panel of a (8×k, by columns) and a panel of b (k×12, by rows) to c, of which the rows are ldc elements apart.
func kernel(k int, a, b, c *float32, ldc int) {
	as, bs := unsafe.Slice(a, k*mr), unsafe.Slice(b, k*nr)
	cs := unsafe.Slice(c, (mr-1)*ldc+nr)
	for y := 0; y < mr; y++ {
		var sum [nr]float32
		for l := 0; l < k; l++ {
			v := as[l*mr+y]
			for x, w := range (*[nr]float32)(bs[l*nr:]) {
				sum[x] += v * w
			}
		}
		for x, v := range sum {
			cs[y*ldc+x] += v
		}
	}
}
