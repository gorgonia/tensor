package tensor

import (
	"reflect"
	"unsafe"

	"gorgonia.org/tensor/internal/storage"
)

// FillValue returns the value used to fill the invalid entries of a masked array
func (t *Dense) FillValue() interface{} {
	switch t.Dtype() {
	case Bool:
		return true
	case Int:
		return int(999999)
	case Int8:
		return int8(99)
	case Int16:
		return int16(9999)
	case Int32:
		return int32(999999)
	case Int64:
		return int64(999999)
	case Uint:
		return uint(999999)
	case Byte:
		return byte(99)
	case Uint8:
		return uint8(99)
	case Uint16:
		return uint16(9999)
	case Uint32:
		return uint32(999999)
	case Uint64:
		return uint64(999999)
	case Float32:
		return float32(1.0e20)
	case Float64:
		return float64(1.0e20)
	case Complex64:
		return complex64(1.0e20 + 0i)
	case Complex128:
		return complex128(1.0e20 + 0i)
	case String:
		return `N/A`
	case Uintptr:
		return uintptr(0x999999)
	case UnsafePointer:
		return unsafe.Pointer(nil)
	default:
		return nil
	}
}

// Filled returns a tensor with masked data replaced by default fill value,
// or by optional passed value
func (t *Dense) Filled(val ...interface{}) (interface{}, error) {
	return t.Clone().(*Dense).FilledInplace(val...)
}

// FilledInplace replaces masked data with default fill value,
// or by optional passed value
func (t *Dense) FilledInplace(val ...interface{}) (interface{}, error) {
	if !t.IsMasked() {
		return t, nil
	}
	fillval := t.FillValue()
	if len(val) > 0 {
		fillval = val[0]
	}
	if t.IsScalar() {
		if t.mask[0] {
			if err := t.setValue(0, fillval); err != nil {
				return nil, err
			}
		}
		return t, nil
	}

	if t.len() == t.Shape().TotalSize() {
		if err := t.fillMasked(fillval); err != nil {
			return nil, err
		}
		return t, nil
	}

	// the elements between the ones of a view belong to other tensors
	it := IteratorFromDense(t)
	for i, _, err := it.NextInvalid(); err == nil; i, _, err = it.NextInvalid() {
		if err := t.setValue(i, fillval); err != nil {
			return nil, err
		}
	}
	return t, nil
}

// fillMasked replaces the masked elements of a tensor without gaps between its elements.
func (t *Dense) fillMasked(val interface{}) error {
	first := 0
	for first < len(t.mask) && !t.mask[first] {
		first++
	}
	if first == len(t.mask) {
		return nil
	}
	if err := t.setValue(first, val); err != nil { // checks the type
		return err
	}

	if t.t.Kind() == reflect.String {
		fillWhere(t.Strings(), t.mask, first)
		return nil
	}
	if !storage.HasPointers(t.t.Type) {
		switch t.t.Size() {
		case 1:
			fillWhere(t.Uint8s(), t.mask, first)
			return nil
		case 2:
			fillWhere(t.Uint16s(), t.mask, first)
			return nil
		case 4:
			fillWhere(t.Uint32s(), t.mask, first)
			return nil
		case 8:
			fillWhere(t.Uint64s(), t.mask, first)
			return nil
		}
	}
	for i := first + 1; i < len(t.mask); i++ {
		if t.mask[i] {
			if err := t.setValue(i, val); err != nil {
				return err
			}
		}
	}
	return nil
}

// fillWhere copies the first masked element to the other ones.
func fillWhere[T any](data []T, mask []bool, first int) {
	x := data[first]
	mask = mask[:len(data)]
	for i := range data {
		v := data[i]
		if mask[i] {
			v = x
		}
		data[i] = v
	}
}
