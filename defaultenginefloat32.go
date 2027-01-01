package tensor

import (
	"github.com/pkg/errors"
	"gorgonia.org/tensor/internal/execution"
	"gorgonia.org/tensor/internal/storage"

	"gorgonia.org/vecf32"
)

func (e Float32Engine) checkThree(a, b Tensor, reuse Tensor) error {
	if !a.IsNativelyAccessible() {
		return errors.Errorf(inaccessibleData, a)
	}
	if !b.IsNativelyAccessible() {
		return errors.Errorf(inaccessibleData, b)
	}

	if reuse != nil && !reuse.IsNativelyAccessible() {
		return errors.Errorf(inaccessibleData, reuse)
	}

	if a.Dtype() != Float32 {
		return errors.Errorf("Expected a to be of Float32. Got %v instead", a.Dtype())
	}
	if a.Dtype() != b.Dtype() {
		return errors.Errorf(typeMismatch, a.Dtype(), b.Dtype())
	}
	if reuse != nil && b.Dtype() != reuse.Dtype() {
		return errors.Errorf("Expected a, b and reuse to have the same Dtype. Got %v, %v and %v instead", a.Dtype(), b.Dtype(), reuse.Dtype())
	}
	return nil
}

func (e Float32Engine) checkTwo(a Tensor, reuse Tensor) error {
	if !a.IsNativelyAccessible() {
		return errors.Errorf(inaccessibleData, a)
	}
	if reuse != nil && !reuse.IsNativelyAccessible() {
		return errors.Errorf(inaccessibleData, reuse)
	}

	if a.Dtype() != Float32 {
		return errors.Errorf("Expected a to be of Float32. Got %v instead", a.Dtype())
	}

	if reuse != nil && reuse.Dtype() != a.Dtype() {
		return errors.Errorf("Expected reuse to be the same as a. Got %v instead", reuse.Dtype())
	}
	return nil
}

// Float32Engine is an execution engine that is optimized to only work with float32s. It assumes all data will are float32s.
//
// Use this engine only as form of optimization. You should probably be using the basic default engine for most cases.
type Float32Engine struct {
	StdEng
}

// WithMaxProcs is like the method of StdEng.
func (e Float32Engine) WithMaxProcs(n int) Float32Engine {
	return Float32Engine{e.StdEng.WithMaxProcs(n)}
}

// makeArray allocates a slice for the array
func (e Float32Engine) makeArray(arr *array, t Dtype, size int) {
	if t != Float32 {
		panic("Float32Engine only creates float32s")
	}
	if size < 0 {
		panic("Cannot have negative sizes when making array")
	}
	arr.Header.Raw = make([]byte, size*4)
	arr.t = t
}

// FMA adds a * x to y. All of them must have the same shape.
func (e Float32Engine) FMA(a, x, y Tensor) (retVal Tensor, err error) {
	if err = e.checkThree(a, x, y); err != nil {
		return nil, errors.Wrap(err, "Failed checks")
	}
	if !inOneLoop(a, y) || !inOneLoop(x, y) {
		return e.StdEng.FMA(a, x, y)
	}

	vecf32.IncrMul(a.hdr().Float32s(), x.hdr().Float32s(), y.hdr().Float32s())
	return y, nil
}

// FMAScalar adds a * x to y, which must have the same shape as a.
func (e Float32Engine) FMAScalar(a Tensor, x interface{}, y Tensor) (retVal Tensor, err error) {
	if err = e.checkTwo(a, y); err != nil {
		return nil, errors.Wrap(err, "Failed checks")
	}
	if p, ok := x.(*float32); ok && p != nil {
		x = *p
	}
	scalar, ok := x.(float32)
	if !ok || !inOneLoop(a, y) {
		return e.StdEng.FMAScalar(a, x, y)
	}

	execution.MulIncrVSF32(a.hdr().Float32s(), scalar, y.hdr().Float32s())
	return y, nil
}

// Add performs a + b elementwise. Both a and b must have the same shape.
// Acceptable FuncOpts are: UseUnsafe(), WithReuse(T), WithIncr(T)
func (e Float32Engine) Add(a Tensor, b Tensor, opts ...FuncOpt) (retVal Tensor, err error) {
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
	var dataA, dataB, dataReuse []float32

	if hdrA, hdrB, hdrReuse, _, _, _, _, _, err = prepDataVV(a, b, reuse); err != nil {
		return nil, errors.Wrapf(err, "Float32Engine.Add")
	}
	dataA = hdrA.Float32s()
	dataB = hdrB.Float32s()
	if hdrReuse != nil {
		dataReuse = hdrReuse.Float32s()
	}

	switch {
	case incr:
		vecf32.IncrAdd(dataA, dataB, dataReuse)
		retVal = reuse
	case toReuse:
		copy(dataReuse, dataA)
		vecf32.Add(dataReuse, dataB)
		retVal = reuse
	case !safe:
		vecf32.Add(dataA, dataB)
		retVal = a
	default:
		ret := a.Clone().(headerer)
		vecf32.Add(ret.hdr().Float32s(), dataB)
		retVal = ret.(Tensor)
	}
	return
}

func (e Float32Engine) Inner(a, b Tensor) (retVal float32, err error) {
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
		return 0, errors.Wrapf(err, opFail, "Float32Engine.Inner")
	}
	bd, incB, err := blasVectorOperand(BD)
	if err != nil {
		return 0, errors.Wrapf(err, opFail, "Float32Engine.Inner")
	}
	return whichblas.Sdot(AD.Size(), ad.Float32s(), incA, bd.Float32s(), incB), nil
}
