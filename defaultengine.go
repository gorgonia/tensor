package tensor

import (
	"github.com/pkg/errors"
	"gorgonia.org/tensor/internal/execution"
)

// StdEng is the default execution engine that comes with the tensors. To use other execution engines, use the WithEngine construction option.
type StdEng struct {
	execution.E
}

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
