package tensor

import (
	"github.com/pkg/errors"
)

// Trace returns the trace of the matrix (i.e. the sum of the diagonal elements). It only works for matrices
func (t *Dense) Trace() (retVal interface{}, err error) {
	e := t.e

	if tracer, ok := e.(Tracer); ok {
		return tracer.Trace(t)
	}
	return nil, errors.Errorf("Engine %T does not support Trace", e)
}

// Inner performs a dot product on two vectors. If t or other are not vectors, it will return an error.
func (t *Dense) Inner(other Tensor) (retVal interface{}, err error) {
	// check that the data is a float
	if err = typeclassCheck(t.t, floatcmplxTypes); err != nil {
		return nil, errors.Wrapf(err, unsupportedDtype, t.t, "Inner")
	}

	// check both are vectors
	if !t.Shape().IsVector() || !other.Shape().IsVector() {
		return nil, errors.Errorf("Inner only works when there are two vectors. t's Shape: %v; other's Shape %v", t.Shape(), other.Shape())
	}

	// we do this check instead of the more common t.Shape()[1] != other.Shape()[0],
	// basically to ensure a similarity with numpy's dot and vectors.
	if t.Shape().TotalSize() != other.Shape().TotalSize() {
		return nil, errors.Errorf(shapeMismatch, t.Shape(), other.Shape())
	}

	e := t.e
	switch ip := e.(type) {
	case InnerProderF32:
		return ip.Inner(t, other)
	case InnerProderF64:
		return ip.Inner(t, other)
	case InnerProder:
		return ip.Inner(t, other)
	}

	return nil, errors.Errorf("Engine does not support Inner()")
}

// MatVecMul performs a matrix-vector multiplication.
func (t *Dense) MatVecMul(other Tensor, opts ...FuncOpt) (retVal *Dense, err error) {
	// check that it's a matrix x vector
	if t.Dims() != 2 || !other.Shape().IsVector() {
		err = errors.Errorf("MatVecMul requires t be a matrix and other to be a vector. Got t's shape: %v, other's shape: %v", t.Shape(), other.Shape())
		return
	}

	// checks that t is mxn matrix
	m := t.Shape()[0]
	n := t.Shape()[1]

	// check shape
	var odim int
	oshape := other.Shape()
	switch {
	case oshape.IsColVec():
		odim = oshape[0]
	case oshape.IsRowVec():
		odim = oshape[1]
	case oshape.IsVector():
		odim = oshape[0]
	default:
		err = errors.Errorf(shapeMismatch, t.Shape(), other.Shape()) // should be unreachable
		return
	}

	if odim != n {
		err = errors.Errorf(shapeMismatch, n, other.Shape())
		return
	}

	expectedShape := Shape{m}

	// check whether retVal has the same size as the resulting matrix would be: mx1
	fo := ParseFuncOpts(opts...)
	defer returnOpOpt(fo)
	if err = checkIncrTensor(fo.Incr(), t.t, expectedShape); err != nil {
		return nil, err
	}
	if retVal, err = handleReuse(fo.Reuse(), t.t, expectedShape, fo.Safe()); err != nil {
		err = errors.Wrapf(err, opFail, "MatVecMul")
		return
	}

	if retVal == nil {
		retVal = recycledDense(t.t, expectedShape, WithEngine(t.e))
		if t.o.IsColMajor() {
			AsFortran(nil)(retVal)
		}
	}

	e := t.e

	if mvm, ok := e.(MatVecMuler); ok {
		if err = mvm.MatVecMul(t, other, retVal); err != nil {
			return nil, errors.Wrapf(err, opFail, "MatVecMul")
		}
		clearMask(retVal)
		return handleIncr(retVal, fo.Reuse(), fo.Incr())
	}
	return nil, errors.New("engine does not support MatVecMul")
}

// MatMul is the basic matrix multiplication that you learned in high school. It takes an optional reuse ndarray, where the ndarray is reused as the result.
// If that isn't passed in,  a new ndarray will be created instead.
func (t *Dense) MatMul(other Tensor, opts ...FuncOpt) (retVal *Dense, err error) {
	// check that both are matrices
	if !t.Shape().IsMatrix() || !other.Shape().IsMatrix() {
		err = errors.Errorf("MatMul requires both operands to be matrices. Got t's shape: %v, other's shape: %v", t.Shape(), other.Shape())
		return
	}

	// checks that t is mxk matrix
	var m, n, k int
	m = t.Shape()[0]
	k = t.Shape()[1]
	n = other.Shape()[1]

	// check shape
	if k != other.Shape()[0] {
		err = errors.Errorf(shapeMismatch, t.Shape(), other.Shape())
		return
	}

	// check whether retVal has the same size as the resulting matrix would be: mxn
	expectedShape := Shape{m, n}

	fo := ParseFuncOpts(opts...)
	defer returnOpOpt(fo)
	if err = checkIncrTensor(fo.Incr(), t.t, expectedShape); err != nil {
		return nil, err
	}
	if retVal, err = handleReuse(fo.Reuse(), t.t, expectedShape, fo.Safe()); err != nil {
		err = errors.Wrapf(err, opFail, "MatMul")
		return
	}

	if retVal == nil {
		retVal = recycledDense(t.t, expectedShape, WithEngine(t.e))
		if t.o.IsColMajor() {
			AsFortran(nil)(retVal)
		}
	}

	e := t.e
	if mm, ok := e.(MatMuler); ok {
		if err = mm.MatMul(t, other, retVal); err != nil {
			return
		}
		clearMask(retVal)
		return handleIncr(retVal, fo.Reuse(), fo.Incr())
	}

	return nil, errors.New("engine does not support MatMul")
}

// Outer finds the outer product of two vectors
func (t *Dense) Outer(other Tensor, opts ...FuncOpt) (retVal *Dense, err error) {
	// check both are vectors
	if !t.Shape().IsVector() || !other.Shape().IsVector() {
		err = errors.Errorf("Outer only works when there are two vectors. t's shape: %v. other's shape: %v", t.Shape(), other.Shape())
		return
	}

	m := t.Size()
	n := other.Size()

	// check whether retVal has the same size as the resulting matrix would be: mxn
	expectedShape := Shape{m, n}

	fo := ParseFuncOpts(opts...)
	defer returnOpOpt(fo)
	if err = checkIncrTensor(fo.Incr(), t.t, expectedShape); err != nil {
		return nil, err
	}
	if retVal, err = handleReuse(fo.Reuse(), t.t, expectedShape, fo.Safe()); err != nil {
		err = errors.Wrapf(err, opFail, "Outer")
		return
	}

	if retVal == nil {
		retVal = recycledDense(t.t, expectedShape, WithEngine(t.e))
		if t.o.IsColMajor() {
			AsFortran(nil)(retVal)
		}
	}

	e := t.e

	// DGER does not have any beta. So the values have to be zeroed first if the tensor is to be reused
	if op, ok := e.(OuterProder); ok {
		clearMask(retVal)
		if other, err = zeroForOuter(retVal, &t, other); err != nil {
			return nil, errors.Wrapf(err, opFail, "Outer")
		}
		if err = op.Outer(t, other, retVal); err != nil {
			return nil, errors.Wrapf(err, opFail, "engine.uter")
		}
		return handleIncr(retVal, fo.Reuse(), fo.Incr())
	}
	return nil, errors.New("engine does not support Outer")
}

// TensorMul is for multiplying Tensors with more than 2 dimensions.
//
// The algorithm is conceptually simple (but tricky to get right):
// 		1. Transpose and reshape the Tensors in such a way that both t and other are 2D matrices
//		2. Use DGEMM to multiply them
//		3. Reshape the results to be the new expected result
//
// This function is a Go implementation of Numpy's tensordot method. It simplifies a lot of what Numpy does.
func (t *Dense) TensorMul(other Tensor, axesA, axesB []int) (retVal *Dense, err error) {
	ts := t.Shape()
	os := other.Shape()

	if len(axesA) != len(axesB) {
		err = errors.Errorf(shapeMismatch, ts, os)
		return
	}

	// the axes are copied, because they are changed below and they belong to the caller
	var notinsA, notinsB []int
	if axesA, notinsA, err = contractedAxes(axesA, len(ts)); err != nil {
		return
	}
	if axesB, notinsB, err = contractedAxes(axesB, len(os)); err != nil {
		return
	}

	n2 := 1
	for i, a := range axesA {
		if ts[a] != os[axesB[i]] {
			err = errors.Errorf(shapeMismatch, ts, os)
			return
		}
		n2 *= ts[a]
	}

	// move the contracted axes to the end of t, and to the start of other. Each list needs memory of its own
	newAxesA := make([]int, 0, len(ts))
	newAxesA = append(append(newAxesA, notinsA...), axesA...)
	newAxesB := make([]int, 0, len(os))
	newAxesB = append(append(newAxesB, axesB...), notinsB...)

	// handle shapes. The sizes are multiplied instead of divided by n2, which is 0 for empty axes
	n1, n3 := 1, 1
	retShape := make([]int, 0, len(notinsA)+len(notinsB)+1)
	for _, ni := range notinsA {
		n1 *= ts[ni]
		retShape = append(retShape, ts[ni])
	}
	for _, ni := range notinsB {
		n3 *= os[ni]
		retShape = append(retShape, os[ni])
	}

	newShapeT := Shape(BorrowInts(2))
	defer ReturnInts(newShapeT)
	newShapeT[0] = n1
	newShapeT[1] = n2

	newShapeO := Shape(BorrowInts(2))
	defer ReturnInts(newShapeO)
	newShapeO[0] = n2
	newShapeO[1] = n3

	// both have to be in row major order, because reshaping keeps the order of the elements in memory
	var doT, doOther *Dense
	if doT, err = permutedCopy(t, newAxesA, newShapeT); err != nil {
		return
	}
	defer ReturnTensor(doT)
	if doOther, err = permutedCopy(other.(*Dense), newAxesB, newShapeO); err != nil {
		return
	}
	defer ReturnTensor(doOther)

	// the magic happens here. Dot is not used, because it treats matrices with one row or column as vectors
	if retVal, err = doT.MatMul(doOther); err != nil {
		return
	}

	if len(retShape) == 0 { // In case a scalar is returned, it should be returned as shape = {1}
		retShape = append(retShape, 1)
	}

	if err = retVal.Reshape(retShape...); err != nil {
		return
	}

	return
}

// contractedAxes returns a copy of the axes in which the negative ones are counted from the end, and the axes that are not
// in the list.
func contractedAxes(axes []int, dims int) (retVal, notins []int, err error) {
	contracted := make([]bool, dims)
	retVal = make([]int, len(axes))
	for i, a := range axes {
		if a < 0 {
			a += dims
		}
		if a < 0 || a >= dims {
			return nil, nil, errors.Errorf(invalidAxis, axes[i], dims)
		}
		if contracted[a] {
			return nil, nil, errors.Errorf(repeatedAxis, a)
		}
		contracted[a] = true
		retVal[i] = a
	}
	for a, ok := range contracted {
		if !ok {
			notins = append(notins, a)
		}
	}
	return retVal, notins, nil
}

// SVD does the Single Value Decomposition for the *Dense.
//
// How it works is it temporarily converts the *Dense into a gonum/mat64 matrix, and uses Gonum's SVD function to perform the SVD.
// In the future, when gonum/lapack fully supports float32, we'll look into rewriting this
func (t *Dense) SVD(uv, full bool) (s, u, v *Dense, err error) {
	e := t.Engine()

	if svder, ok := e.(SVDer); ok {
		var sT, uT, vT Tensor
		if sT, uT, vT, err = svder.SVD(t, uv, full); err != nil {
			return nil, nil, nil, errors.Wrap(err, "Error while performing *Dense.SVD")
		}
		if s, err = assertDense(sT); err != nil {
			return nil, nil, nil, errors.Wrapf(err, "sT is not *Dense (uv %t full %t). Got %T instead", uv, full, sT)
		}
		// if not uv and not full, u can be nil
		if u, err = assertDense(uT); err != nil && !(!uv && !full) {
			return nil, nil, nil, errors.Wrapf(err, "uT is not *Dense (uv %t full %t). Got %T instead", uv, full, uT)
		}
		// if not uv and not full, v can be nil
		if v, err = assertDense(vT); err != nil && !(!uv && !full) {
			return nil, nil, nil, errors.Wrapf(err, "vT is not *Dense (uv %t full %t). Got %T instead", uv, full, vT)
		}
		return s, u, v, nil
	}
	return nil, nil, nil, errors.New("Engine does not support SVD")
}

/* UTILITY FUNCTIONS */

// checkIncrTensor checks the tensor that a result is added to, if there is one. It is called before anything is written.
func checkIncrTensor(incr Tensor, expectedType Dtype, expectedShape Shape) error {
	if incr == nil {
		return nil
	}
	if _, ok := incr.(*Dense); !ok {
		return errors.Errorf(extractionFail, "*Dense", incr)
	}
	if incr.Dtype() != expectedType {
		return errors.Errorf(dtypeMismatch, expectedType, incr.Dtype())
	}
	if !expectedShape.Eq(incr.Shape()) {
		return errors.Errorf(shapeMismatch, expectedShape, incr.Shape())
	}
	return nil
}

// handleReuse extracts a *Dense from Tensor, and checks the type and the shape of the reuse Tensor
func handleReuse(reuse Tensor, expectedType Dtype, expectedShape Shape, safe bool) (retVal *Dense, err error) {
	if reuse != nil {
		if retVal, err = assertDense(reuse); err != nil {
			err = errors.Wrapf(err, opFail, "handling reuse")
			return
		}
		if retVal.t != expectedType {
			return nil, errors.Errorf(dtypeMismatch, expectedType, retVal.t)
		}
		if !safe {
			return
		}
		if retVal.len() != retVal.Shape().TotalSize() && !retVal.IsScalar() {
			// a view with gaps between its elements cannot be reshaped, because the gaps belong to another tensor
			if retVal.Dims() != expectedShape.Dims() || !retVal.Shape().Eq(expectedShape) {
				return nil, errors.Errorf(shapeMismatch, expectedShape, retVal.Shape())
			}
			return
		}
		if err = reuseCheckShape(retVal, expectedShape); err != nil {
			err = errors.Wrapf(err, "Unable to process reuse *Dense Tensor. Shape error.")
			return
		}
		return
	}
	return
}

// handleIncr is the cleanup step for when there is an Tensor to increment. If the result tensor is the same as the reuse Tensor, the result tensor gets returned to the pool
func handleIncr(res *Dense, reuse, incr Tensor) (retVal *Dense, err error) {
	// handle increments
	if incr != nil {
		incrD := incr.(*Dense)
		if _, err = incrD.Add(res, UseUnsafe()); err != nil {
			return
		}
		// vecAdd(incr.data, retVal.data)

		// return retVal to pool - if and only if retVal is not reuse
		// reuse indicates that someone else also has the reference to the *Dense
		if res != reuse {
			ReturnTensor(res)
		}

		// then
		retVal = incrD
		return
	}

	return res, nil
}
