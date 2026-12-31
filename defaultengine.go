package tensor

import (
	"runtime"

	"github.com/pkg/errors"
	"gorgonia.org/tensor/internal/execution"
)

// StdEng is the default execution engine that comes with the tensors. To use other execution engines, use the WithEngine construction option.
type StdEng struct {
	execution.E

	maxProcs int // 0 if there is no limit
}

// WithMaxProcs returns an engine that uses up to n processors at the same time, for the operations that can use more than one. The limit
// is GOMAXPROCS if n is not positive.
//
// Each operation has this limit, so operations that run at the same time use more processors together. Products like MatMul use the engine of
// their first operand. The results have the limit too.
//
// SVD has no limit, because it uses the BLAS of Gonum's blas64 package. That can be limited for the whole program with
//		blas64.Use(tensor.LimitBLAS(gonum.Implementation{}, n))
// An implementation of BLAS that is not in Go has to be limited in its own way.
func (e StdEng) WithMaxProcs(n int) StdEng {
	e.maxProcs = max(0, n)
	return e
}

// procs returns the number of processors that an operation may use.
func (e StdEng) procs() int {
	if n := runtime.GOMAXPROCS(0); e.maxProcs == 0 || n < e.maxProcs {
		return n
	}
	return e.maxProcs
}

// blas returns the BLAS to use, with the limit of the engine if that is lower than its own.
func (e StdEng) blas() BLAS { return LimitBLAS(whichblas, e.maxProcs) }

// makeArray allocates a slice for the array
func (e StdEng) makeArray(arr *array, t Dtype, size int) {
	arr.Raw = malloc(t, size)
	arr.t = t
}

func (e StdEng) AllocAccessible() bool             { return true }
func (e StdEng) Alloc(size int64) (Memory, error)  { return nil, noopError{} }
func (e StdEng) Free(mem Memory, size int64) error { return nil }
func (e StdEng) Memset(mem Memory, val interface{}) error {
	if ms, ok := mem.(MemSetter); ok {
		return ms.Memset(val)
	}
	return errors.Errorf("Cannot memset %v with StdEng", mem)
}

func (e StdEng) Memclr(mem Memory) {
	if z, ok := mem.(Zeroer); ok {
		z.Zero()
	}
	return
}

func (e StdEng) Memcpy(dst, src Memory) error {
	to, from := arrayOf(dst), arrayOf(src)
	if to == nil || from == nil {
		return errors.Errorf("Failed to copy %T %T", dst, src)
	}
	if to.t != from.t {
		return errors.Errorf(typeMismatch, to.t, from.t)
	}
	copyArray(to, from)
	return nil
}

// arrayOf returns the array of a tensor or an array, or nil for other types.
func arrayOf(mem Memory) *array {
	switch m := mem.(type) {
	case *array:
		return m
	case arrayer:
		return m.arrPtr()
	}
	return nil
}

func (e StdEng) Accessible(mem Memory) (Memory, error) { return mem, nil }

func (e StdEng) WorksWith(order DataOrder) bool { return true }

func (e StdEng) checkAccessible(t Tensor) error {
	if !t.IsNativelyAccessible() {
		return errors.Errorf(inaccessibleData, t)
	}
	return nil
}
