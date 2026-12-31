//go:build (linux || darwin) && !noasm

package gemm

func init() { boundsTests = append(boundsTests, TestKernelBounds) }
