//go:build !arm64 && (!amd64 || noasm)

package gemm

import "gonum.org/v1/gonum/blas/gonum"

// Default is the fastest BLAS in Go for this architecture.
type Default = gonum.Implementation
