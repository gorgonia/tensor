package tensor

import (
	"github.com/pkg/errors"
)

// this file handles matops. While by default most of these matops should already have been defined as part of the
// Tensor interface, not all are possible(for example, concatenating a sparse tensor), hence the need for the following functions

// Narrow narrows the tensor.
func Narrow(t Tensor, dim, start, length int) (View, error) {
	dim, err := resolveAxis(dim, t.Dims())
	if err != nil {
		return nil, err
	}

	slices := make([]Slice, MinInt(dim+1, t.Dims()))
	slices[dim] = S(start, start+length, 1)

	return t.Slice(slices...)
}

// Repeat repeats a Tensor along the axis and given the number of repeats.
func Repeat(t Tensor, axis int, repeats ...int) (retVal Tensor, err error) {
	if r, ok := t.Engine().(Repeater); ok {
		return r.Repeat(t, axis, repeats...)
	}
	return nil, errors.New("Engine does not support Repeat")
}

// RepeatReuse repeats a Tensor along the axis and the given number of repeats, and puts the results in the provided reuse tensor. If the reuse tensor is not correctly sized, then  an error will be given, but the results will still be valid.
func RepeatReuse(t, reuse Tensor, axis int, repeats ...int) (retval Tensor, err error) {
	if r, ok := t.Engine().(Repeater); ok {
		return r.RepeatReuse(t, reuse, axis, repeats...)
	}
	return nil, errors.New("Engine does not support Repeat")
}

// T safely transposes a Tensor. It returns a tensor that is not a view of the input tensor - rather, the data is all copied.
func T(t Tensor, axes ...int) (retVal Tensor, err error) {
	switch tt := t.(type) {
	case *Dense:
		return tt.SafeT(axes...)
	case *CS:
		cloned := tt.Clone().(*CS)
		if err = cloned.T(axes...); err != nil {
			return nil, err
		}
		return cloned, nil
	}
	return nil, errors.Errorf("T is not supported for %T", t)
}

// Transpose performs transposition of a tensor according to its axes.
func Transpose(t Tensor, axes ...int) (retVal Tensor, err error) {
	switch tt := t.(type) {
	case *Dense:
		if ret, ok := transposeDirect(tt, axes); ok {
			return ret, nil
		}
		var ret *Dense
		if ret, err = tt.SafeT(axes...); err != nil {
			return
		}
		ret.Transpose()
		retVal = ret
		return
	case *CS:
		return T(tt, axes...) // the values of sparse matrices do not move
	}
	return nil, errors.Errorf("Transpose is not supported for %T", t)
}

// Concat concatenates a list of Tensors. At the moment the operation only supports Tensors of the same type
// (*Dense can only be concatenated with a bunch of *Dense, CSCs can only be concatenated with a bunch of CSC, etc)
func Concat(axis int, t Tensor, others ...Tensor) (retVal Tensor, err error) {
	switch T := t.(type) {
	case *Dense:
		ts := make([]*Dense, len(others))
		for i, o := range others {
			if ot, ok := o.(*Dense); ok {
				ts[i] = ot
				continue
			}
			return nil, errors.Errorf("Expected all Tensors to be *Dense")
		}
		return T.Concat(axis, ts...)
	}
	if len(others) == 0 {
		if _, err = resolveAxis(axis, t.Dims()); err != nil {
			return nil, err
		}
		return t.Clone().(Tensor), nil
	}
	return nil, errors.Errorf("Concat is not supported for %T", t)
}

// Copy copies a tensor to another. For *Dense views, only the relevant slots are copied.
func Copy(dst, src Tensor) error {
	switch st := src.(type) {
	case DenseTensor:
		dt, ok := dst.(DenseTensor)
		if !ok {
			return errors.Errorf("Cannot copy from DenseTensor to %T", dst)
		}
		if dt.Dtype() != st.Dtype() {
			return errors.Errorf(dtypeMismatch, dt.Dtype(), st.Dtype())
		}

		_, err := copyDenseIter(dt, st, nil, nil)
		return err
	case *CS:
		return Copy(dst, st.Dense())
	default:
		return errors.Errorf("NYI for Copy %T", src)
	}
}

// Stack stacks a list of other Tensors. At the moment the operation only supports Tensors of the same type.
// (*Dense can only be stacked with *Dense... etc)
//
// The result is always a new Tensor with one more axis, even if there is only one Tensor to stack. Negative axes count from
// the end of the shape of the result.
func Stack(axis int, t Tensor, others ...Tensor) (retVal Tensor, err error) {
	switch T := t.(type) {
	case DenseTensor:
		var dts []DenseTensor
		if dts, err = tensorsToDenseTensors(others); err != nil {
			return nil, errors.Wrap(err, "Cannot  convert others into a slice of DenseTensors")
		}
		return T.stackDense(axis, dts...)
	}
	return nil, errors.Errorf("Stack is not supported for %T", t)
}

// Materialize takes a View and copies out the data into a new allocation.
func Materialize(t Tensor) Tensor {
	switch tt := t.(type) {
	case View:
		return tt.Materialize()
	default:
		return t
	}
}

// Diag returns a vector with the diagonal of a matrix, or a square matrix with the elements of a vector in its diagonal and
// zeros everywhere else.
func Diag(t Tensor) (retVal Tensor, err error) {
	if d, ok := t.Engine().(Diager); ok {
		return d.Diag(t)
	}
	return nil, errors.Errorf("Unable to perform diagonalization of tensor ")
}

// ByIndices allows for selection of value of `a`  byt the indices listed in the `indices` tensor.
// The `indices` tensor has to be a vector-like tensor of ints.
func ByIndices(a, indices Tensor, axis int, opts ...FuncOpt) (retVal Tensor, err error) {
	if axis >= a.Shape().Dims() {
		return nil, errors.Errorf("Cannot select by indices on axis %d. Input only has %d dims", axis, a.Shape().Dims())
	}
	if sbi, ok := a.Engine().(ByIndiceser); ok {
		return sbi.SelectByIndices(a, indices, axis, opts...)
	}
	return nil, errors.Errorf("Unable to select by indices. Engine %T does not support that.", a.Engine())
}

// ByIndicesB is the backpropagation of ByIndices.
func ByIndicesB(a, b, indices Tensor, axis int, opts ...FuncOpt) (retVal Tensor, err error) {
	if axis >= a.Shape().Dims() {
		return nil, errors.Errorf("Cannot select by indices on axis %d. Input only has %d dims", axis, a.Shape().Dims())
	}
	if sbi, ok := a.Engine().(ByIndiceser); ok {
		return sbi.SelectByIndicesB(a, b, indices, axis, opts...)
	}
	return nil, errors.Errorf("Unable to select by indices. Engine %T does not support that.", a.Engine())
}

// LogSoftMax applies log softmax to the given tensor.
func LogSoftMax(x Tensor, axis int, opts ...FuncOpt) (retVal Tensor, err error) {
	if sm, ok := x.Engine().(SoftMaxer); ok {
		return sm.LogSoftMax(x, axis, opts...)
	}

	return nil, errors.Errorf("Unable to apply LogSoftMax. Engine %T does not support that.", x.Engine())
}

// SoftMax applies softmax to the given tensor.
func SoftMax(x Tensor, axis int, opts ...FuncOpt) (retVal Tensor, err error) {
	if sm, ok := x.Engine().(SoftMaxer); ok {
		return sm.SoftMax(x, axis, opts...)
	}

	return nil, errors.Errorf("Unable to apply SoftMax. Engine %T does not support that.", x.Engine())
}

// SoftMaxB applies softmax backwards operation
func SoftMaxB(output, grad Tensor, axis int, opts ...FuncOpt) (retVal Tensor, err error) {
	if sm, ok := output.Engine().(SoftMaxer); ok {
		return sm.SoftMaxB(output, grad, axis, opts...)
	}

	return nil, errors.Errorf("Unable to apply SoftMaxB. Engine %T does not support that.", output.Engine())
}

// LogSoftMaxB applies softmax backwards operation
func LogSoftMaxB(output, grad Tensor, axis int, opts ...FuncOpt) (retVal Tensor, err error) {
	if sm, ok := output.Engine().(SoftMaxer); ok {
		return sm.LogSoftMaxB(output, grad, axis, opts...)
	}

	return nil, errors.Errorf("Unable to apply SoftMaxB. Engine %T does not support that.", output.Engine())
}
