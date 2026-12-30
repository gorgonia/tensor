//go:build !noasm

package gemm

func init() { boundsTests = append(boundsTests, TestKernelBounds) }
