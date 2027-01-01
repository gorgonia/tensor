package tensor

import (
	"math"
	"reflect"

	"github.com/pkg/errors"
	"gonum.org/v1/gonum/blas"
	"gonum.org/v1/gonum/mat"
)

// Trace returns the trace of a matrix (i.e. the sum of the diagonal elements). If the Tensor provided is not a matrix, it will return an error
func (e StdEng) Trace(t Tensor) (retVal interface{}, err error) {
	if t.Dims() != 2 {
		err = errors.Errorf(dimMismatch, 2, t.Dims())
		return
	}

	if err = typeclassCheck(t.Dtype(), numberTypes); err != nil {
		return nil, errors.Wrap(err, "Trace")
	}
	if m, ok := t.(*CS); ok {
		t = m.Dense()
	}

	rstride := t.Strides()[0]
	cstride := t.Strides()[1]

	r := t.Shape()[0]
	c := t.Shape()[1]

	m := MinInt(r, c)
	stride := rstride + cstride

	switch data := t.Data().(type) {
	case []int:
		var trace int
		for i := 0; i < m; i++ {
			trace += data[i*stride]
		}
		retVal = trace
	case []int8:
		var trace int8
		for i := 0; i < m; i++ {
			trace += data[i*stride]
		}
		retVal = trace
	case []int16:
		var trace int16
		for i := 0; i < m; i++ {
			trace += data[i*stride]
		}
		retVal = trace
	case []int32:
		var trace int32
		for i := 0; i < m; i++ {
			trace += data[i*stride]
		}
		retVal = trace
	case []int64:
		var trace int64
		for i := 0; i < m; i++ {
			trace += data[i*stride]
		}
		retVal = trace
	case []uint:
		var trace uint
		for i := 0; i < m; i++ {
			trace += data[i*stride]
		}
		retVal = trace
	case []uint8:
		var trace uint8
		for i := 0; i < m; i++ {
			trace += data[i*stride]
		}
		retVal = trace
	case []uint16:
		var trace uint16
		for i := 0; i < m; i++ {
			trace += data[i*stride]
		}
		retVal = trace
	case []uint32:
		var trace uint32
		for i := 0; i < m; i++ {
			trace += data[i*stride]
		}
		retVal = trace
	case []uint64:
		var trace uint64
		for i := 0; i < m; i++ {
			trace += data[i*stride]
		}
		retVal = trace
	case []float32:
		var trace float32
		for i := 0; i < m; i++ {
			trace += data[i*stride]
		}
		retVal = trace
	case []float64:
		var trace float64
		for i := 0; i < m; i++ {
			trace += data[i*stride]
		}
		retVal = trace
	case []complex64:
		var trace complex64
		for i := 0; i < m; i++ {
			trace += data[i*stride]
		}
		retVal = trace
	case []complex128:
		var trace complex128
		for i := 0; i < m; i++ {
			trace += data[i*stride]
		}
		retVal = trace
	}
	return
}

// keepLimit gives a new result the engine e, if it has another StdEng because it was calculated by the engine of the second operand.
func (e StdEng) keepLimit(result Tensor, err error) (Tensor, error) {
	if t, ok := result.(*Dense); ok && err == nil {
		if _, ok := t.e.(StdEng); ok {
			WithEngine(e)(t)
		}
	}
	return result, err
}

func (e StdEng) Dot(x, y Tensor, opts ...FuncOpt) (retVal Tensor, err error) {
	if _, ok := x.(DenseTensor); !ok {
		err = errors.Errorf("Engine only supports working on x that is a DenseTensor. Got %T instead", x)
		return
	}

	if _, ok := y.(DenseTensor); !ok {
		err = errors.Errorf("Engine only supports working on y that is a DenseTensor. Got %T instead", y)
		return
	}

	var a, b DenseTensor
	if a, err = getFloatDenseTensor(x); err != nil {
		err = errors.Wrapf(err, opFail, "Dot")
		return
	}
	if b, err = getFloatDenseTensor(y); err != nil {
		err = errors.Wrapf(err, opFail, "Dot")
		return
	}

	fo := ParseFuncOpts(opts...)

	var reuse, incr DenseTensor
	if reuse, err = getFloatDenseTensor(fo.reuse); err != nil {
		err = errors.Wrapf(err, opFail, "Dot - reuse")
		return

	}

	if incr, err = getFloatDenseTensor(fo.incr); err != nil {
		err = errors.Wrapf(err, opFail, "Dot - incr")
		return
	}
	for _, t := range []DenseTensor{b, reuse, incr} {
		if t != nil && t.Dtype() != a.Dtype() {
			return nil, errors.Wrapf(errors.Errorf(dtypeMismatch, a.Dtype(), t.Dtype()), opFail, "Dot")
		}
	}

	switch {
	case a.IsScalar() && b.IsScalar():
		var res interface{}
		switch a.Dtype().Kind() {
		case reflect.Float64:
			res = a.GetF64(0) * b.GetF64(0)
		case reflect.Float32:
			res = a.GetF32(0) * b.GetF32(0)
		}

		return writeDot(New(FromScalar(res), WithEngine(e)), reuse, incr)
	case a.IsScalar():
		switch {
		case incr != nil:
			return Mul(a.ScalarValue(), b, WithIncr(incr))
		case reuse != nil:
			return Mul(a.ScalarValue(), b, WithReuse(reuse))
		}
		// default moved out
		return e.keepLimit(Mul(a.ScalarValue(), b))
	case b.IsScalar():
		switch {
		case incr != nil:
			return Mul(a, b.ScalarValue(), WithIncr(incr))
		case reuse != nil:
			return Mul(a, b.ScalarValue(), WithReuse(reuse))
		}
		return Mul(a, b.ScalarValue())
	}

	switch {
	case a.IsVector():
		switch {
		case b.IsVector():
			// check size
			if a.Shape().TotalSize() != b.Shape().TotalSize() {
				err = errors.Errorf(shapeMismatch, a.Shape(), b.Shape())
				return
			}
			var ret interface{}
			if ret, err = e.Inner(a, b); err != nil {
				return nil, errors.Wrapf(err, opFail, "Dot")
			}
			return writeDot(New(FromScalar(ret), WithEngine(e)), reuse, incr)
		case b.IsMatrix():
			if b, err = transposedView(b); err != nil {
				return nil, errors.Wrapf(err, opFail, "Dot")
			}
			switch {
			case reuse != nil && incr != nil:
				return b.MatVecMul(a, WithReuse(reuse), WithIncr(incr))
			case reuse != nil:
				return b.MatVecMul(a, WithReuse(reuse))
			case incr != nil:
				return b.MatVecMul(a, WithIncr(incr))
			default:
			}
			return e.keepLimit(b.MatVecMul(a))
		default:

		}
	case a.IsMatrix():
		switch {
		case b.IsVector():
			switch {
			case reuse != nil && incr != nil:
				return a.MatVecMul(b, WithReuse(reuse), WithIncr(incr))
			case reuse != nil:
				return a.MatVecMul(b, WithReuse(reuse))
			case incr != nil:
				return a.MatVecMul(b, WithIncr(incr))
			default:
			}
			return a.MatVecMul(b)

		case b.IsMatrix():
			switch {
			case reuse != nil && incr != nil:
				return a.MatMul(b, WithReuse(reuse), WithIncr(incr))
			case reuse != nil:
				return a.MatMul(b, WithReuse(reuse))
			case incr != nil:
				return a.MatMul(b, WithIncr(incr))
			default:
			}
			return a.MatMul(b)
		default:
		}
	default:
	}

	as := a.Shape()
	bs := b.Shape()
	axesA := BorrowInts(1)
	axesB := BorrowInts(1)
	defer ReturnInts(axesA)
	defer ReturnInts(axesB)

	var lastA, secondLastB int

	lastA = len(as) - 1
	axesA[0] = lastA
	if len(bs) >= 2 {
		secondLastB = len(bs) - 2
	} else {
		secondLastB = 0
	}
	axesB[0] = secondLastB

	if as[lastA] != bs[secondLastB] {
		err = errors.Errorf(shapeMismatch, as, bs)
		return
	}

	var rd *Dense
	if rd, err = a.TensorMul(b, axesA, axesB); err != nil {
		return nil, errors.Wrapf(err, opFail, "Dot")
	}

	return writeDot(rd, reuse, incr)
}

// writeDot writes the result of a dot product to the reuse tensor, and adds it to the incr tensor, if there are any.
func writeDot(res *Dense, reuse, incr DenseTensor) (Tensor, error) {
	if incr != nil {
		if err := checkIncrTensor(incr, res.t, res.Shape()); err != nil {
			return nil, errors.Wrapf(err, opFail, "Dot")
		}
	}
	if reuse != nil {
		dst, err := handleReuse(reuse, res.t, res.Shape(), true)
		if err != nil {
			return nil, errors.Wrapf(err, opFail, "Dot")
		}
		if _, err = copyDenseIter(dst, res, nil, nil); err != nil {
			return nil, errors.Wrapf(err, opFail, "Dot")
		}
		clearMask(dst)
		ReturnTensor(res)
		res = dst
	}
	if incr == nil {
		return res, nil
	}
	ret, err := handleIncr(res, reuse, incr)
	if err != nil {
		return nil, errors.Wrapf(err, opFail, "Dot")
	}
	return ret, nil
}

// TODO: make it take DenseTensor
func (e StdEng) SVD(a Tensor, uv, full bool) (s, u, v Tensor, err error) {
	var t *Dense
	var ok bool
	if err = e.checkAccessible(a); err != nil {
		return nil, nil, nil, errors.Wrapf(err, "opFail %v", "SVD")
	}
	if t, ok = a.(*Dense); !ok {
		return nil, nil, nil, errors.Errorf("StdEng only performs SVDs for DenseTensors. Got %T instead", a)
	}
	if err = typeclassCheck(a.Dtype(), floatTypes); err != nil {
		return nil, nil, nil, errors.Errorf("StdEng can only perform SVDs for float64 and float32 type. Got tensor of %v instead", t.Dtype())
	}

	if !t.IsMatrix() {
		return nil, nil, nil, errors.Errorf(dimMismatch, 2, t.Dims())
	}
	if t.Shape().TotalSize() == 0 {
		return nil, nil, nil, errors.Errorf("Cannot compute the SVD of an empty matrix of shape %v", t.Shape())
	}

	var m *mat.Dense
	var svd mat.SVD

	if m, err = ToMat64(t, UseUnsafe()); err != nil {
		return
	}
	// Factorize never returns for these numbers
	for i, rows := 0, t.Shape()[0]; i < rows; i++ {
		for _, x := range m.RawRowView(i) {
			if math.IsNaN(x) || math.IsInf(x, 0) {
				return nil, nil, nil, errors.Errorf("Cannot compute the SVD of a matrix with %v", x)
			}
		}
	}

	switch {
	case full && uv:
		ok = svd.Factorize(m, mat.SVDFull)
	case !full && uv:
		ok = svd.Factorize(m, mat.SVDThin)
	case full && !uv:
		// illogical state - if you specify "full", you WANT the UV matrices
		// error
		err = errors.Errorf("SVD requires computation of `u` and `v` matrices if `full` was specified.")
		return
	default:
		// by default, we return only the singular values
		ok = svd.Factorize(m, mat.SVDNone)
	}

	if !ok {
		// error
		err = errors.Errorf("Unable to compute SVD")
		return
	}

	// extract values
	var um, vm mat.Dense
	s = recycledDense(Float64, Shape{MinInt(t.Shape()[0], t.Shape()[1])}, WithEngine(e))
	svd.Values(s.Data().([]float64))
	if uv {
		svd.UTo(&um)
		svd.VTo(&vm)
		// vm.VFromSVD(&svd)

		uu, vv := FromMat64(&um, UseUnsafe(), As(t.t)), FromMat64(&vm, UseUnsafe(), As(t.t))
		WithEngine(e)(uu)
		WithEngine(e)(vv)
		u, v = uu, vv
	}

	return
}

// Inner is a thin layer over BLAS's D/Sdot.
// It returns a scalar value, wrapped in an interface{}, which is not quite nice.
func (e StdEng) Inner(a, b Tensor) (retVal interface{}, err error) {
	var ad, bd DenseTensor
	if ad, bd, err = e.checkTwoFloatComplexTensors(a, b); err != nil {
		return nil, errors.Wrapf(err, opFail, "StdEng.Inner")
	}

	ad, incA, err := blasVectorOperand(ad)
	if err != nil {
		return nil, errors.Wrapf(err, opFail, "StdEng.Inner")
	}
	bd, incB, err := blasVectorOperand(bd)
	if err != nil {
		return nil, errors.Wrapf(err, opFail, "StdEng.Inner")
	}
	n := ad.Shape().TotalSize()

	switch ad.Dtype() {
	case Float32:
		retVal = whichblas.Sdot(n, ad.Float32s(), incA, bd.Float32s(), incB)
	case Float64:
		retVal = whichblas.Ddot(n, ad.Float64s(), incA, bd.Float64s(), incB)
	case Complex64:
		retVal = whichblas.Cdotu(n, ad.Complex64s(), incA, bd.Complex64s(), incB)
	case Complex128:
		retVal = whichblas.Zdotu(n, ad.Complex128s(), incA, bd.Complex128s(), incB)
	}
	return
}

// MatVecMul is a thin layer over BLAS' DGEMV
// Because DGEMV computes:
//
//	y = αA * x + βy
//
// we set beta to 0, so we don't have to manually zero out the reused/retval tensor data
func (e StdEng) MatVecMul(a, b, prealloc Tensor) (err error) {
	// check all are DenseTensors
	var ad, bd, pd DenseTensor
	if ad, bd, pd, err = e.checkThreeFloatComplexTensors(a, b, prealloc); err != nil {
		return errors.Wrapf(err, opFail, "StdEng.MatVecMul")
	}

	if !pd.Shape().IsVector() && !pd.Shape().IsScalarEquiv() {
		return errors.Errorf("Expected a vector for the result. Got a tensor of shape %v", pd.Shape())
	}
	if ad.Shape().TotalSize() == 0 || bd.Shape().TotalSize() == 0 {
		return zeroProduct(pd) // BLAS does not support empty matrices
	}
	incY, ok := blasIncOf(pd)
	if !ok || overlaps(pd, ad) || overlaps(pd, bd) {
		return e.viaTemporary(pd, func(tmp DenseTensor) error { return e.MatVecMul(a, b, tmp) })
	}
	ad, matA, err := blasMatrixOperand(ad)
	if err != nil {
		return errors.Wrapf(err, opFail, "StdEng.MatVecMul")
	}
	bd, incX, err := blasVectorOperand(bd)
	if err != nil {
		return errors.Wrapf(err, opFail, "StdEng.MatVecMul")
	}

	// the size of the matrix as it is in memory
	m, n := ad.Shape()[0], ad.Shape()[1]
	if matA.trans != blas.NoTrans {
		m, n = n, m
	}

	switch ad.Dtype() {
	case Float64:
		whichblas.Dgemv(matA.trans, m, n, 1, ad.Float64s(), matA.stride, bd.Float64s(), incX, 0, pd.Float64s(), incY)
	case Float32:
		whichblas.Sgemv(matA.trans, m, n, 1, ad.Float32s(), matA.stride, bd.Float32s(), incX, 0, pd.Float32s(), incY)
	case Complex64:
		whichblas.Cgemv(matA.trans, m, n, 1, ad.Complex64s(), matA.stride, bd.Complex64s(), incX, 0, pd.Complex64s(), incY)
	case Complex128:
		whichblas.Zgemv(matA.trans, m, n, 1, ad.Complex128s(), matA.stride, bd.Complex128s(), incX, 0, pd.Complex128s(), incY)
	default:
		return errors.Errorf(typeNYI, "matVecMul", bd.Data())
	}

	return nil
}

// MatMul is a thin layer over DGEMM.
// DGEMM computes:
//
//	C = αA * B +  βC
//
// To prevent needless zeroing out of the slice, we just set β to 0
func (e StdEng) MatMul(a, b, prealloc Tensor) (err error) {
	// check all are DenseTensors
	var ad, bd, pd DenseTensor
	if ad, bd, pd, err = e.checkThreeFloatComplexTensors(a, b, prealloc); err != nil {
		return errors.Wrapf(err, opFail, "StdEng.MatMul")
	}

	if pd.Dims() != 2 {
		return errors.Errorf(dimMismatch, 2, pd.Dims())
	}
	if ad.Shape().TotalSize() == 0 || bd.Shape().TotalSize() == 0 {
		return zeroProduct(pd) // BLAS does not support empty matrices
	}
	matC, ok := blasMatrixOf(pd)
	if !ok || overlaps(pd, ad) || overlaps(pd, bd) {
		return e.viaTemporary(pd, func(tmp DenseTensor) error { return e.MatMul(a, b, tmp) })
	}
	ad, matA, err := blasMatrixOperand(ad)
	if err != nil {
		return errors.Wrapf(err, opFail, "StdEng.MatMul")
	}
	bd, matB, err := blasMatrixOperand(bd)
	if err != nil {
		return errors.Wrapf(err, opFail, "StdEng.MatMul")
	}

	// get result shapes. k is the shared dimension
	// a is (m, k)
	// b is (k, n)
	// c is (m, n)
	m, k, n := ad.Shape()[0], ad.Shape()[1], bd.Shape()[1]

	if matC.trans != blas.NoTrans {
		// BLAS cannot write the transpose of the result, but Cᵀ = Bᵀ * Aᵀ
		ad, bd = bd, ad
		matA, matB = matB.flip(), matA.flip()
		m, n = n, m
	}

	switch ad.Dtype() {
	case Float64:
		e.blas().Dgemm(matA.trans, matB.trans, m, n, k, 1, ad.Float64s(), matA.stride, bd.Float64s(), matB.stride, 0, pd.Float64s(), matC.stride)
	case Float32:
		e.blas().Sgemm(matA.trans, matB.trans, m, n, k, 1, ad.Float32s(), matA.stride, bd.Float32s(), matB.stride, 0, pd.Float32s(), matC.stride)
	case Complex64:
		whichblas.Cgemm(matA.trans, matB.trans, m, n, k, 1, ad.Complex64s(), matA.stride, bd.Complex64s(), matB.stride, 0, pd.Complex64s(), matC.stride)
	case Complex128:
		whichblas.Zgemm(matA.trans, matB.trans, m, n, k, 1, ad.Complex128s(), matA.stride, bd.Complex128s(), matB.stride, 0, pd.Complex128s(), matC.stride)
	default:
		return errors.Errorf(typeNYI, "matMul", ad.Data())
	}
	return nil
}

// Outer is a thin wrapper over S/Dger
func (e StdEng) Outer(a, b, prealloc Tensor) (err error) {
	// check all are DenseTensors
	var ad, bd, pd DenseTensor
	if ad, bd, pd, err = e.checkThreeFloatComplexTensors(a, b, prealloc); err != nil {
		return errors.Wrapf(err, opFail, "StdEng.Outer")
	}

	if pd.Dims() != 2 {
		return errors.Errorf(dimMismatch, 2, pd.Dims())
	}
	if pd.Shape().TotalSize() == 0 {
		return nil
	}
	matC, ok := blasMatrixOf(pd)
	if !ok {
		return e.viaTemporary(pd, func(tmp DenseTensor) error { return e.Outer(a, b, tmp) })
	}
	ad, incX, err := blasVectorOperand(ad)
	if err != nil {
		return errors.Wrapf(err, opFail, "StdEng.Outer")
	}
	bd, incY, err := blasVectorOperand(bd)
	if err != nil {
		return errors.Wrapf(err, opFail, "StdEng.Outer")
	}

	m, n := ad.Shape().TotalSize(), bd.Shape().TotalSize()
	if matC.trans != blas.NoTrans {
		// the transpose of the result is the outer product of b and a
		ad, bd = bd, ad
		incX, incY = incY, incX
		m, n = n, m
	}

	switch ad.Dtype() {
	case Float64:
		whichblas.Dger(m, n, 1, ad.Float64s(), incX, bd.Float64s(), incY, pd.Float64s(), matC.stride)
	case Float32:
		whichblas.Sger(m, n, 1, ad.Float32s(), incX, bd.Float32s(), incY, pd.Float32s(), matC.stride)
	case Complex64:
		whichblas.Cgeru(m, n, 1, ad.Complex64s(), incX, bd.Complex64s(), incY, pd.Complex64s(), matC.stride)
	case Complex128:
		whichblas.Zgeru(m, n, 1, ad.Complex128s(), incX, bd.Complex128s(), incY, pd.Complex128s(), matC.stride)
	default:
		return errors.Errorf(typeNYI, "outer", b.Data())
	}
	return nil
}

/* UNEXPORTED UTILITY FUNCTIONS */

// viaTemporary calls fn with a new tensor for the result, and then copies the result to dst. It is for when BLAS cannot
// write to dst, because of its layout, or because it shares memory with an operand.
func (e StdEng) viaTemporary(dst DenseTensor, fn func(tmp DenseTensor) error) error {
	tmp := New(Of(dst.Dtype()), WithShape(dst.Shape().Clone()...), WithEngine(dst.Engine()))
	if err := fn(tmp); err != nil {
		return err
	}
	_, err := copyDenseIter(dst, tmp, nil, nil)
	return err
}

func (e StdEng) checkTwoFloatTensors(a, b Tensor) (ad, bd DenseTensor, err error) {
	if err = e.checkAccessible(a); err != nil {
		return nil, nil, errors.Wrap(err, "checkTwoTensors: a is not accessible")
	}
	if err = e.checkAccessible(b); err != nil {
		return nil, nil, errors.Wrap(err, "checkTwoTensors: a is not accessible")
	}

	if a.Dtype() != b.Dtype() {
		return nil, nil, errors.New("Expected a and b to have the same Dtype")
	}

	if ad, err = getFloatDenseTensor(a); err != nil {
		return nil, nil, errors.Wrap(err, "checkTwoTensors expects a to be be a DenseTensor")
	}
	if bd, err = getFloatDenseTensor(b); err != nil {
		return nil, nil, errors.Wrap(err, "checkTwoTensors expects b to be be a DenseTensor")
	}
	return
}

func (e StdEng) checkThreeFloatTensors(a, b, ret Tensor) (ad, bd, retVal DenseTensor, err error) {
	if err = e.checkAccessible(a); err != nil {
		return nil, nil, nil, errors.Wrap(err, "checkThreeTensors: a is not accessible")
	}
	if err = e.checkAccessible(b); err != nil {
		return nil, nil, nil, errors.Wrap(err, "checkThreeTensors: a is not accessible")
	}
	if err = e.checkAccessible(ret); err != nil {
		return nil, nil, nil, errors.Wrap(err, "checkThreeTensors: ret is not accessible")
	}

	if a.Dtype() != b.Dtype() || b.Dtype() != ret.Dtype() {
		return nil, nil, nil, errors.New("Expected a and b and retVal all to have the same Dtype")
	}

	if ad, err = getFloatDenseTensor(a); err != nil {
		return nil, nil, nil, errors.Wrap(err, "checkTwoTensors expects a to be be a DenseTensor")
	}
	if bd, err = getFloatDenseTensor(b); err != nil {
		return nil, nil, nil, errors.Wrap(err, "checkTwoTensors expects b to be be a DenseTensor")
	}
	if retVal, err = getFloatDenseTensor(ret); err != nil {
		return nil, nil, nil, errors.Wrap(err, "checkTwoTensors expects retVal to be be a DenseTensor")
	}
	return
}

func (e StdEng) checkTwoFloatComplexTensors(a, b Tensor) (ad, bd DenseTensor, err error) {
	if err = e.checkAccessible(a); err != nil {
		return nil, nil, errors.Wrap(err, "checkTwoTensors: a is not accessible")
	}
	if err = e.checkAccessible(b); err != nil {
		return nil, nil, errors.Wrap(err, "checkTwoTensors: a is not accessible")
	}

	if a.Dtype() != b.Dtype() {
		return nil, nil, errors.New("Expected a and b to have the same Dtype")
	}

	if ad, err = getFloatComplexDenseTensor(a); err != nil {
		return nil, nil, errors.Wrap(err, "checkTwoTensors expects a to be be a DenseTensor")
	}
	if bd, err = getFloatComplexDenseTensor(b); err != nil {
		return nil, nil, errors.Wrap(err, "checkTwoTensors expects b to be be a DenseTensor")
	}
	return
}

func (e StdEng) checkThreeFloatComplexTensors(a, b, ret Tensor) (ad, bd, retVal DenseTensor, err error) {
	if err = e.checkAccessible(a); err != nil {
		return nil, nil, nil, errors.Wrap(err, "checkThreeTensors: a is not accessible")
	}
	if err = e.checkAccessible(b); err != nil {
		return nil, nil, nil, errors.Wrap(err, "checkThreeTensors: a is not accessible")
	}
	if err = e.checkAccessible(ret); err != nil {
		return nil, nil, nil, errors.Wrap(err, "checkThreeTensors: ret is not accessible")
	}

	if a.Dtype() != b.Dtype() || b.Dtype() != ret.Dtype() {
		return nil, nil, nil, errors.New("Expected a and b and retVal all to have the same Dtype")
	}

	if ad, err = getFloatComplexDenseTensor(a); err != nil {
		return nil, nil, nil, errors.Wrap(err, "checkTwoTensors expects a to be be a DenseTensor")
	}
	if bd, err = getFloatComplexDenseTensor(b); err != nil {
		return nil, nil, nil, errors.Wrap(err, "checkTwoTensors expects b to be be a DenseTensor")
	}
	if retVal, err = getFloatComplexDenseTensor(ret); err != nil {
		return nil, nil, nil, errors.Wrap(err, "checkTwoTensors expects retVal to be be a DenseTensor")
	}
	return
}
