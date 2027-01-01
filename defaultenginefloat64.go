package tensor

import (
	"github.com/pkg/errors"
	"gorgonia.org/tensor/internal/execution"
	"gorgonia.org/tensor/internal/storage"

	"gorgonia.org/vecf64"
)

func (e Float64Engine) checkThree(a, b Tensor, reuse Tensor) error {
	if !a.IsNativelyAccessible() {
		return errors.Errorf(inaccessibleData, a)
	}
	if !b.IsNativelyAccessible() {
		return errors.Errorf(inaccessibleData, b)
	}

	if reuse != nil && !reuse.IsNativelyAccessible() {
		return errors.Errorf(inaccessibleData, reuse)
	}

	if a.Dtype() != Float64 {
		return errors.Errorf("Expected a to be of Float64. Got %v instead", a.Dtype())
	}
	if a.Dtype() != b.Dtype() {
		return errors.Errorf(typeMismatch, a.Dtype(), b.Dtype())
	}
	if reuse != nil && b.Dtype() != reuse.Dtype() {
		return errors.Errorf("Expected a, b and reuse to have the same Dtype. Got %v, %v and %v instead", a.Dtype(), b.Dtype(), reuse.Dtype())
	}
	return nil
}

func (e Float64Engine) checkTwo(a Tensor, reuse Tensor) error {
	if !a.IsNativelyAccessible() {
		return errors.Errorf(inaccessibleData, a)
	}
	if reuse != nil && !reuse.IsNativelyAccessible() {
		return errors.Errorf(inaccessibleData, reuse)
	}

	if a.Dtype() != Float64 {
		return errors.Errorf("Expected a to be of Float64. Got %v instead", a.Dtype())
	}

	if reuse != nil && reuse.Dtype() != a.Dtype() {
		return errors.Errorf("Expected reuse to be the same as a. Got %v instead", reuse.Dtype())
	}
	return nil
}

// Float64Engine is an execution engine that is optimized to only work with float64s. It assumes all data will are float64s.
//
// Use this engine only as form of optimization. You should probably be using the basic default engine for most cases.
type Float64Engine struct {
	StdEng
}

// WithMaxProcs is like the method of StdEng.
func (e Float64Engine) WithMaxProcs(n int) Float64Engine {
	return Float64Engine{e.StdEng.WithMaxProcs(n)}
}

// makeArray allocates a slice for the array
func (e Float64Engine) makeArray(arr *array, t Dtype, size int) {
	if t != Float64 {
		panic("Float64Engine only creates float64s")
	}
	arr.Header.Raw = make([]byte, size*8)
	arr.t = t
}

// FMA adds a * x to y. All of them must have the same shape.
func (e Float64Engine) FMA(a, x, y Tensor) (retVal Tensor, err error) {
	if err = e.checkThree(a, x, y); err != nil {
		return nil, errors.Wrap(err, "Failed checks")
	}
	if !inOneLoop(a, y) || !inOneLoop(x, y) {
		return e.StdEng.FMA(a, x, y)
	}

	vecf64.IncrMul(a.hdr().Float64s(), x.hdr().Float64s(), y.hdr().Float64s())
	return y, nil
}

// FMAScalar adds a * x to y, which must have the same shape as a.
func (e Float64Engine) FMAScalar(a Tensor, x interface{}, y Tensor) (retVal Tensor, err error) {
	if err = e.checkTwo(a, y); err != nil {
		return nil, errors.Wrap(err, "Failed checks")
	}
	if p, ok := x.(*float64); ok && p != nil {
		x = *p
	}
	scalar, ok := x.(float64)
	if !ok || !inOneLoop(a, y) {
		return e.StdEng.FMAScalar(a, x, y)
	}

	execution.MulIncrVSF64(a.hdr().Float64s(), scalar, y.hdr().Float64s())
	return y, nil
}

// Add performs a + b elementwise. Both a and b must have the same shape.
// Acceptable FuncOpts are: UseUnsafe(), WithReuse(T), WithIncr(T)
func (e Float64Engine) Add(a Tensor, b Tensor, opts ...FuncOpt) (retVal Tensor, err error) {
	// masked tensors with one element do not require an iterator
	if a.RequiresIterator() || b.RequiresIterator() || isMasked(a) || isMasked(b) || !a.DataOrder().HasSameOrder(b.DataOrder()) {
		return e.StdEng.Add(a, b, opts...)
	}
	if err = binaryCheck(a, b, floatTypes); err != nil {
		return nil, errors.Wrap(err, "Add failed")
	}
	a, b = preserveOperands(a, b, false, opts...)

	var reuse DenseTensor
	var safe, toReuse, incr bool
	if reuse, safe, toReuse, incr, _, err = handleFuncOpts(a.Shape(), a.Dtype(), a.DataOrder(), true, opts...); err != nil {
		return nil, errors.Wrap(err, "Unable to handle funcOpts")
	}
	if err = e.checkThree(a, b, reuse); err != nil {
		return nil, errors.Wrap(err, "Failed checks")
	}
	if reuse != nil && (reuse.RequiresIterator() || isMasked(reuse) || !reuse.DataOrder().HasSameOrder(a.DataOrder())) {
		return e.StdEng.Add(a, b, opts...)
	}

	var hdrA, hdrB, hdrReuse *storage.Header
	var dataA, dataB, dataReuse []float64

	if hdrA, hdrB, hdrReuse, _, _, _, _, _, err = prepDataVV(a, b, reuse); err != nil {
		return nil, errors.Wrapf(err, "Float64Engine.Add")
	}
	dataA = hdrA.Float64s()
	dataB = hdrB.Float64s()
	if hdrReuse != nil {
		dataReuse = hdrReuse.Float64s()
	}

	switch {
	case incr:
		vecf64.IncrAdd(dataA, dataB, dataReuse)
		retVal = reuse
	case toReuse:
		copy(dataReuse, dataA)
		vecf64.Add(dataReuse, dataB)
		retVal = reuse
	case !safe:
		vecf64.Add(dataA, dataB)
		retVal = a
	default:
		ret := a.Clone().(headerer)
		vecf64.Add(ret.hdr().Float64s(), dataB)
		retVal = ret.(Tensor)
	}
	return
}

func (e Float64Engine) Inner(a, b Tensor) (retVal float64, err error) {
	var AD, BD *Dense
	var ok bool

	if AD, ok = a.(*Dense); !ok {
		return 0, errors.Errorf("a is not a *Dense")
	}
	if BD, ok = b.(*Dense); !ok {
		return 0, errors.Errorf("b is not a *Dense")
	}

	ad, incA, err := blasVectorOperand(AD)
	if err != nil {
		return 0, errors.Wrapf(err, opFail, "Float64Engine.Inner")
	}
	bd, incB, err := blasVectorOperand(BD)
	if err != nil {
		return 0, errors.Wrapf(err, opFail, "Float64Engine.Inner")
	}
	return whichblas.Ddot(AD.Size(), ad.Float64s(), incA, bd.Float64s(), incB), nil
}
