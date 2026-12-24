package tensor

import (
	"reflect"

	"github.com/pkg/errors"
)

type maskedReduceFn func(Tensor) interface{}

// MaskedReduce applies a reduction function of type maskedReduceFn to mask, and returns
// either an int, or another array. Negative axes count from the end. It returns -1 if the axis is out of bounds.
func MaskedReduce(t *Dense, retType Dtype, fn maskedReduceFn, axis ...int) interface{} {
	if len(axis) == 0 {
		return fn(t)
	}
	ax := axis[0]
	if ax < 0 {
		ax += t.Dims()
	}
	if ax < 0 || ax >= t.Dims() {
		return -1
	}
	if t.Dims() == 1 {
		return fn(t)
	}

	// the result has all the axes, except the one that is reduced
	shape := make(Shape, 0, t.Dims()-1)
	shape = append(shape, t.Shape()[:ax]...)
	shape = append(shape, t.Shape()[ax+1:]...)
	retVal := New(Of(retType), WithShape(shape...))
	strides := shape.CalcStrides()

	slices := make([]Slice, t.Dims())
	for i := 0; i < shape.TotalSize(); i++ {
		coord, err := Itol(i, shape, strides)
		if err != nil {
			panic(err)
		}
		for d, c := range coord {
			if d >= ax {
				d++
			}
			slices[d] = makeRS(c, c+1)
		}
		lane, err := t.Slice(slices...)
		if err != nil {
			panic(err)
		}
		retVal.Set(i, fn(lane.(*Dense)))
	}
	return retVal
}

// MaskedAny returns True if any mask elements evaluate to True.
// If object is not masked, returns false
// !!! Not the same as numpy's, which looks at data elements and not at mask
// Instead, equivalent to numpy ma.getmask(t).any(axis)
func (t *Dense) MaskedAny(axis ...int) interface{} {
	return MaskedReduce(t, Bool, doMaskAny, axis...)
}

// MaskedAll returns True if all mask elements evaluate to True.
// If object is not masked, returns false
// !!! Not the same as numpy's, which looks at data elements and not at mask
// Instead, equivalent to numpy ma.getmask(t).all(axis)
func (t *Dense) MaskedAll(axis ...int) interface{} {
	return MaskedReduce(t, Bool, doMaskAll, axis...)
}

// MaskedCount counts the masked elements of the array (optionally along the given axis)
// returns -1 if axis out of bounds
func (t *Dense) MaskedCount(axis ...int) interface{} {
	return MaskedReduce(t, Int, doMaskCt, axis...)
}

// NonMaskedCount counts the non-masked elements of the array (optionally along the given axis)
// returns -1 if axis out of bounds
// MaskedCount counts the masked elements of the array (optionally along the given axis)
// returns -1 if axis out of bounds
func (t *Dense) NonMaskedCount(axis ...int) interface{} {
	return MaskedReduce(t, Int, doNonMaskCt, axis...)
}

func doMaskAll(T Tensor) interface{} {
	switch t := T.(type) {
	case *Dense:
		if !t.IsMasked() {
			return false
		}
		m := t.mask
		if len(t.mask) == t.Size() {
			for _, v := range m {
				if !v {
					return false
				}
			}
		} else {
			it := IteratorFromDense(t)
			i, _, _ := it.NextValid()
			if i != -1 {
				return false
			}
		}
		return true

	default:
		panic("Incompatible type")
	}
}

func doMaskAny(T Tensor) interface{} {
	switch t := T.(type) {
	case *Dense:
		if !t.IsMasked() {
			return false
		}
		m := t.mask
		if len(t.mask) == t.Size() {
			for _, v := range m {
				if v {
					return true
				}
			}
		} else {
			it := IteratorFromDense(t)
			i, _, _ := it.NextInvalid()
			if i != -1 {
				return true
			}
		}
		return false

	default:
		panic("Incompatible type")
	}
}

func doMaskCt(T Tensor) interface{} {
	switch t := T.(type) {
	case *Dense:
		// non masked case
		if !t.IsMasked() {
			return 0
		}

		count := 0
		m := t.mask
		if len(t.mask) == t.Size() {
			for _, v := range m {
				if v {
					count++
				}
			}
		} else {
			it := IteratorFromDense(t)
			for _, _, err := it.NextInvalid(); err == nil; _, _, err = it.NextInvalid() {
				count++
			}
		}
		return count
	default:
		panic("Incompatible type")
	}
}

func doNonMaskCt(T Tensor) interface{} {
	switch t := T.(type) {
	case *Dense:
		if !t.IsMasked() {
			return t.Size()
		}
		return t.Size() - doMaskCt(t).(int)
	default:
		panic("Incompatible type")
	}
}

/* -----------
************ Finding masked data
----------*/

// flatRuns returns the ranges of consecutive elements that are masked, or that are not. They are indices of the flattened
// tensor, which is in row major order for all data orders and views.
func (t *Dense) flatRuns(masked bool) []Slice {
	retVal := make([]Slice, 0, 4)
	start, at := -1, 0 // start is -1 outside of a range
	it := newFlatIterator(&t.AP)
	for i, err := it.Next(); err == nil; i, err = it.Next() {
		switch isMasked := t.IsMasked() && t.mask[i]; {
		case isMasked == masked && start < 0:
			start = at
		case isMasked != masked && start >= 0:
			retVal = append(retVal, makeRS(start, at))
			start = -1
		}
		at++
	}
	if start >= 0 {
		retVal = append(retVal, makeRS(start, at))
	}
	return retVal
}

func flatEdges(runs []Slice) (int, int) {
	if len(runs) == 0 {
		return -1, -1
	}
	return runs[0].Start(), runs[len(runs)-1].End() - 1
}

// FlatNotMaskedContiguous is used to find contiguous unmasked data in a masked array.
// Applies to a flattened version of the array, in row major order.
// Returns:A sorted sequence of slices (start index, end index).
func (t *Dense) FlatNotMaskedContiguous() []Slice { return t.flatRuns(false) }

// FlatMaskedContiguous is used to find contiguous masked data in a masked array.
// Applies to a flattened version of the array, in row major order.
// Returns:A sorted sequence of slices (start index, end index).
func (t *Dense) FlatMaskedContiguous() []Slice { return t.flatRuns(true) }

// FlatNotMaskedEdges is used to find the indices of the first and last unmasked values
// Applies to a flattened version of the array, in row major order.
// Returns: A pair of ints. -1 if all values are masked.
func (t *Dense) FlatNotMaskedEdges() (int, int) { return flatEdges(t.flatRuns(false)) }

// FlatMaskedEdges is used to find the indices of the first and last masked values
// Applies to a flattened version of the array, in row major order.
// Returns: A pair of ints. -1 if all values are unmasked.
func (t *Dense) FlatMaskedEdges() (int, int) { return flatEdges(t.flatRuns(true)) }

// ClumpMasked returns a list of slices corresponding to the masked clumps of a 1-D array
// Added to match numpy function names
func (t *Dense) ClumpMasked() []Slice {
	return t.FlatMaskedContiguous()
}

// ClumpUnmasked returns a list of slices corresponding to the unmasked clumps of a 1-D array
// Added to match numpy function names
func (t *Dense) ClumpUnmasked() []Slice {
	return t.FlatNotMaskedContiguous()
}

// checkMaskValues checks that a method that masks elements by value supports the type of t, and that the values have it too.
func (t *Dense) checkMaskValues(name string, tc *typeclass, values ...interface{}) error {
	if !t.IsNativelyAccessible() {
		return errors.Errorf(inaccessibleData, t)
	}
	if err := typeclassCheck(t.t, tc); err != nil {
		return errors.Wrapf(err, "%s failed", name)
	}
	if builtin := t.t.Name() != "" && (t.t.PkgPath() == "" || t.t.Kind() == reflect.UnsafePointer); !builtin {
		return errors.Errorf("%s failed: elements of type %v are not supported", name, t.t) // it was added with Register
	}
	for _, v := range values {
		if err := scalarDtypeCheck(t, v); err != nil {
			return errors.Wrapf(err, "%s failed", name)
		}
	}
	return nil
}
