package tensor

import (
	"reflect"

	"github.com/pkg/errors"
	"gorgonia.org/tensor/internal/storage"
	// "log"
)

func handleFuncOpts(expShape Shape, expType Dtype, o DataOrder, strict bool, opts ...FuncOpt) (reuse DenseTensor, safe, toReuse, incr, same bool, err error) {
	fo := ParseFuncOpts(opts...)

	reuseT, incr := fo.IncrReuse()
	safe = fo.Safe()
	same = fo.Same()
	toReuse = reuseT != nil

	if toReuse {
		if reuse, err = getDenseTensor(reuseT); err != nil {
			returnOpOpt(fo)
			err = errors.Wrapf(err, "Cannot reuse a Tensor that isn't a DenseTensor. Got %T instead", reuseT)
			return
		}

		if reuse != nil && !reuse.IsNativelyAccessible() {
			returnOpOpt(fo)
			err = errors.Errorf(inaccessibleData, reuse)
			return
		}

		if (strict || same) && reuse.Dtype() != expType {
			returnOpOpt(fo)
			err = errors.Errorf(typeMismatch, expType, reuse.Dtype())
			err = errors.Wrapf(err, "Cannot use reuse")
			return
		}
		if !strict {
			// comparisons can write to tensors of two types. It has to be checked before the reuse tensor is changed below
			if _, err = cmpResultType(reuse, expType, incr, same); err != nil {
				returnOpOpt(fo)
				return
			}
		}

		if hasGaps(reuse) {
			returnOpOpt(fo)
			err = checkReuseWithGaps(reuse, expShape)
			return
		}

		if reuse.len() != expShape.TotalSize() && !expShape.IsScalar() {
			returnOpOpt(fo)
			err = errors.Errorf(shapeMismatch, reuse.Shape(), expShape)
			err = errors.Wrapf(err, "Cannot use reuse: shape mismatch - reuse.len() %v, expShape.TotalSize() %v", reuse.len(), expShape.TotalSize())
			return
		}
		if !reuse.Shape().Eq(expShape) {
			// Reshape can copy the elements of a slice, and then the result would not be written to the original tensor
			if reuse.DataOrder().IsNotContiguous() && reuse.parentTensor() != nil {
				returnOpOpt(fo)
				err = errors.Errorf(shapeMismatch, reuse.Shape(), expShape)
				err = errors.Wrap(err, "Cannot use reuse: slices cannot be reshaped")
				return
			}
			cloned := expShape.Clone()
			if err = reuse.Reshape(cloned...); err != nil {
				return

			}
			ReturnInts([]int(cloned))
		}

		if !incr && reuse != nil {
			matchDataOrder(reuse, o)
			// err = reuse.reshape(expShape...)
		}

	}
	returnOpOpt(fo)
	return
}

// hasGaps returns true if there are elements between those of t that do not belong to it, like in many slices.
func hasGaps(t DenseTensor) bool { return t.len() != t.Shape().TotalSize() }

// checkReuseWithGaps checks that a result can be written to a tensor with gaps between its elements. Unlike other tensors,
// it cannot be reshaped. Its data order does not matter, because it is always walked with an iterator.
func checkReuseWithGaps(reuse DenseTensor, expShape Shape) error {
	if reuse.Shape().Eq(expShape) {
		return nil
	}
	return errors.Wrap(errors.Errorf(shapeMismatch, expShape, reuse.Shape()), "Cannot use reuse")
}

// matchDataOrder changes the data order of a reuse tensor. Its elements are about to be overwritten, so they are not moved.
func matchDataOrder(reuse DenseTensor, o DataOrder) {
	if reuse.DataOrder().HasSameOrder(o) {
		return
	}
	reuse.setDataOrder(o)

	// the strides of views and transposed tensors are kept, because they are always walked with an iterator
	if ap := reuse.Info(); ap.o.IsContiguous() && reuse.oldAP().IsZero() {
		ap.strides = ap.calcStrides()
	}
}

// resultDataOrder returns the data order of the result of a binary operation. It is the order of the first operand,
// unless that is sparse. The result of an operation on a sparse and a dense tensor is laid out like the dense one.
func resultDataOrder(a, b Tensor) DataOrder {
	if _, ok := a.(*CS); ok {
		if _, ok := b.(DenseTensor); ok {
			return b.DataOrder()
		}
	}
	return a.DataOrder()
}

// resultMemory returns the existing tensor that the result of an operation on a will be written to, which is nil if there
// is none. copied indicates that a is copied to it before the operation.
func resultMemory(a Tensor, opts ...FuncOpt) (dest DenseTensor, copied bool) {
	if len(opts) == 0 {
		return nil, false
	}
	fo := ParseFuncOpts(opts...)
	reuseT, incr := fo.IncrReuse()
	safe := fo.Safe()
	returnOpOpt(fo)

	switch {
	case reuseT != nil:
		dest, _ = reuseT.(DenseTensor)
		return dest, !incr
	case !safe:
		dest, _ = a.(DenseTensor)
	}
	return dest, false
}

// preserveOperand returns the tensor to read the only tensor operand of an operation from. It is a, unless writing the
// result would destroy elements of a before they are read. In that case, it is a copy of a.
func preserveOperand(a Tensor, opts ...FuncOpt) Tensor {
	dest, copied := resultMemory(a, opts...)
	a = preserveFrom(dest, a)
	packOperands(dest, copied, &a)
	return a
}

// preserveOperands is the equivalent of preserveOperand for the operands of a binary operation.
//
// elementwise indicates that when no iterators are needed, the operation reads both operands and writes the result
// one element at a time, instead of copying a to the reuse tensor first.
func preserveOperands(a, b Tensor, elementwise bool, opts ...FuncOpt) (retA, retB Tensor) {
	dest, copied := resultMemory(a, opts...)
	defer func() { packOperands(dest, copied, &retA, &retB) }()
	if dest == nil {
		return a, b
	}

	bd, ok := b.(DenseTensor)
	if ok && copied && sharesMemory(dest, bd) {
		inOnePass := elementwise && sameElements(dest, bd) &&
			!a.RequiresIterator() && !bd.RequiresIterator() && !dest.RequiresIterator() &&
			a.DataOrder().HasSameOrder(bd.DataOrder())
		if !inOnePass {
			b = bd.Clone().(Tensor)
		}
	} else {
		b = preserveFrom(dest, b)
	}
	return preserveFrom(dest, a), b
}

// preserveFrom returns a copy of t if some of its elements are in the memory of dest, but at other coordinates.
// Otherwise it returns t, because every element of t is read before the same element of dest is written.
func preserveFrom(dest DenseTensor, t Tensor) Tensor {
	if dest == nil {
		return t
	}
	td, ok := t.(DenseTensor)
	if !ok || sameElements(dest, td) || !sharesMemory(dest, td) {
		return t
	}
	return td.Clone().(Tensor)
}

// sameElements returns true if every coordinate of a and b refers to the same memory.
func sameElements(a, b DenseTensor) bool {
	if a.len() == 0 || b.len() == 0 {
		return false
	}
	return a.Uintptr() == b.Uintptr() && a.Shape().Eq(b.Shape()) && Shape(a.Strides()).Eq(Shape(b.Strides()))
}

// sharesMemory returns true if any of the elements of a and b are in the same memory.
// Unlike overlaps, it does not consider the spare capacity after the elements.
func sharesMemory(a, b DenseTensor) bool {
	if a.len() == 0 || b.len() == 0 {
		return false
	}
	startA, startB := a.Uintptr(), b.Uintptr()
	return startA < startB+b.MemSize() && startB < startA+a.MemSize()
}

func binaryCheck(a, b Tensor, tc *typeclass) (err error) {
	// check if the tensors are accessible
	if !a.IsNativelyAccessible() {
		return errors.Errorf(inaccessibleData, a)
	}

	if !b.IsNativelyAccessible() {
		return errors.Errorf(inaccessibleData, b)
	}

	at := a.Dtype()
	bt := b.Dtype()
	if tc != nil {
		if err = typeclassCheck(at, tc); err != nil {
			return errors.Wrapf(err, typeclassMismatch, "a")
		}
		if err = typeclassCheck(bt, tc); err != nil {
			return errors.Wrapf(err, typeclassMismatch, "b")
		}
	}

	if at.Kind() != bt.Kind() {
		return errors.Errorf(typeMismatch, at, bt)
	}
	if !a.Shape().Eq(b.Shape()) {
		return errors.Errorf(shapeMismatch, b.Shape(), a.Shape())
	}
	return nil
}

func unaryCheck(a Tensor, tc *typeclass) error {
	if !a.IsNativelyAccessible() {
		return errors.Errorf(inaccessibleData, a)
	}
	at := a.Dtype()
	if tc != nil {
		if err := typeclassCheck(at, tc); err != nil {
			return errors.Wrapf(err, typeclassMismatch, "a")
		}
	}
	return nil
}

// scalarDtypeCheck checks that a scalar value has the same dtype as the dtype of a given tensor.
func scalarDtypeCheck(a Tensor, b interface{}) error {
	var dt Dtype
	switch bt := b.(type) {
	case Dtyper:
		dt = bt.Dtype()
	default:
		t := reflect.TypeOf(b)
		dt = Dtype{t}
	}

	if a.Dtype() != dt {
		return errors.Errorf("Expected scalar to have the same Dtype as the tensor (%v). Got %T instead ", a.Dtype(), b)
	}
	return nil
}

// prepDataVV prepares the data given the input and reuse tensors. It also retruns several indicators
//
// useIter indicates that the iterator methods should be used.
// swap indicates that the operands are swapped.
func prepDataVV(a, b Tensor, reuse Tensor) (dataA, dataB, dataReuse *storage.Header, ait, bit, iit Iterator, useIter, swap bool, err error) {
	// get data
	dataA = a.hdr()
	dataB = b.hdr()
	if reuse != nil {
		dataReuse = reuse.hdr()
	}

	// iter
	useIter = a.RequiresIterator() ||
		b.RequiresIterator() ||
		(reuse != nil && reuse.RequiresIterator()) ||
		!a.DataOrder().HasSameOrder(b.DataOrder()) ||
		(reuse != nil && (!a.DataOrder().HasSameOrder(reuse.DataOrder()) || !b.DataOrder().HasSameOrder(reuse.DataOrder())))
	if useIter {
		ait = a.Iterator()
		bit = b.Iterator()
		if reuse != nil {
			iit = reuse.Iterator()
		}
	}

	// swap
	if _, ok := a.(*CS); ok {
		if _, ok := b.(DenseTensor); ok {
			swap = true
			dataA, dataB = dataB, dataA
			ait, bit = bit, ait
		}
	}

	return
}

// inOneLoop returns true if an operation can add its results for the elements of a to y in one loop over their memory:
// they have the same shape and layout, no masks, and they don't share memory.
func inOneLoop(a, y Tensor) bool {
	ad, ok := a.(*Dense)
	if !ok {
		return false
	}
	yd, ok := y.(*Dense)
	return ok && ad.Shape().Eq(yd.Shape()) && ad.len() == yd.len() &&
		!ad.RequiresIterator() && !yd.RequiresIterator() && ad.DataOrder().HasSameOrder(yd.DataOrder()) &&
		!ad.IsMasked() && !yd.IsMasked() && !sharesMemory(ad, yd)
}

func prepDataVS(a Tensor, b interface{}, reuse Tensor) (dataA, dataB, dataReuse *storage.Header, ait, iit Iterator, useIter bool, newAlloc bool, err error) {
	// get data
	dataA = a.hdr()
	dataB, newAlloc = scalarToHeader(b)
	if reuse != nil {
		dataReuse = reuse.hdr()
	}

	if a.IsScalar() {
		return
	}
	useIter = a.RequiresIterator() ||
		(reuse != nil && reuse.RequiresIterator()) ||
		(reuse != nil && !reuse.DataOrder().HasSameOrder(a.DataOrder()))
	if useIter {
		ait = a.Iterator()
		if reuse != nil {
			iit = reuse.Iterator()
		}
	}
	return
}

func prepDataSV(a interface{}, b Tensor, reuse Tensor) (dataA, dataB, dataReuse *storage.Header, bit, iit Iterator, useIter bool, newAlloc bool, err error) {
	// get data
	dataA, newAlloc = scalarToHeader(a)
	dataB = b.hdr()
	if reuse != nil {
		dataReuse = reuse.hdr()
	}

	// get iterator
	if b.IsScalar() {
		return
	}
	useIter = b.RequiresIterator() ||
		(reuse != nil && reuse.RequiresIterator()) ||
		(reuse != nil && !reuse.DataOrder().HasSameOrder(b.DataOrder()))

	if useIter {
		bit = b.Iterator()
		if reuse != nil {
			iit = reuse.Iterator()
		}
	}
	return
}

func prepDataUnary(a Tensor, reuse Tensor) (dataA, dataReuse *storage.Header, ait, rit Iterator, useIter bool, err error) {
	// get data
	dataA = a.hdr()
	if reuse != nil {
		dataReuse = reuse.hdr()
	}

	// get iterator
	if a.RequiresIterator() ||
		(reuse != nil && (reuse.RequiresIterator() || !reuse.DataOrder().HasSameOrder(a.DataOrder()))) {
		ait = a.Iterator()
		if reuse != nil {
			rit = reuse.Iterator()
		}
		useIter = true
	}
	return
}

// cmpResultType returns whether the result of a comparison has the type of the operands instead of booleans. Like in PyTorch,
// zeros and ones are written, or added, to a tensor that has the type of the operands. It is an error if the tensor cannot
// hold the result.
func cmpResultType(reuse DenseTensor, operands Dtype, incr, same bool) (bool, error) {
	switch {
	case reuse == nil || same:
		return same, nil
	case reuse.Dtype() == Bool && !incr:
		return false, nil
	case reuse.Dtype() == Bool:
		return false, errors.New("the result of a comparison cannot be added to a tensor of booleans")
	case reuse.Dtype() == operands && typeclassCheck(operands, numberTypes) == nil:
		return true, nil
	}
	return false, errors.Wrap(errors.Errorf(typeMismatch, operands, reuse.Dtype()), "Cannot use reuse")
}

// addToIncr adds the result of an operation to the tensor passed in with WithIncr.
func (e StdEng) addToIncr(incr DenseTensor, result Tensor, err error) (Tensor, error) {
	if err != nil {
		return nil, err
	}
	// the masked elements of the result are not added, but they do not become masked in the increment tensor
	var mask []bool
	mt, ok := incr.(MaskedTensor)
	restore := ok && isMasked(result)
	if restore && mt.IsMasked() {
		mask = append(mask, mt.Mask()...)
	}
	undo := maskResult(incr, true, result)
	retVal, err := e.Add(incr, result, UseUnsafe())
	if undo != nil {
		undo(retVal, err)
	}
	if restore {
		mt.SetMask(mask)
	}
	ReturnTensor(result)
	return retVal, err
}

// minPacked is the number of elements from which it is faster to copy an operand than to iterate on it.
const minPacked = 128

// packOperands replaces the operands that are not in contiguous memory, or not in the same order as the others, with copies
// that are. An iterator takes about ten times longer for each element than an operation, and copying them does not need one.
//
// dest is where the result is written to, or nil if it is a new tensor. If toReuse is true, dest is a reuse tensor, which
// gets the data order of the first operand.
func packOperands(dest DenseTensor, toReuse bool, operands ...*Tensor) {
	order := (*operands[0]).DataOrder()
	if dest != nil {
		if dest.RequiresIterator() {
			return // an iterator is needed anyway
		}
		if !toReuse {
			order = dest.DataOrder()
		}
	}
	for _, operand := range operands {
		t, ok := (*operand).(*Dense)
		if !ok || t.IsMasked() || !t.IsNativelyAccessible() || t.Shape().TotalSize() < minPacked {
			return
		}
		if DenseTensor(t) == dest && t.RequiresIterator() {
			return
		}
	}
	for _, operand := range operands {
		t := (*operand).(*Dense)
		if !t.RequiresIterator() && t.DataOrder().HasSameOrder(order) {
			continue
		}
		opts := []ConsOpt{Of(t.t), WithShape(t.Shape().Clone()...)} // other engines may not be able to allocate
		if order.IsColMajor() {
			opts = append(opts, AsFortran(nil))
		}
		packed := New(opts...)
		if _, err := copyDenseIter(packed, t, nil, nil); err != nil {
			return // the operation can still iterate on the operand
		}
		packed.e, packed.oe = t.e, t.oe
		*operand = packed
	}
}

// slowResult returns the tensor that the result of an operation will be written to, if that is faster by calculating the
// result in contiguous memory first: an iterator is needed to write to it, and it has enough elements. incr is true if the
// result is added to it. Tensors with masks always need iterators.
func slowResult(opts []FuncOpt, operands ...Tensor) (dest *Dense, incr bool) {
	if len(opts) == 0 {
		return nil, false
	}
	fo := ParseFuncOpts(opts...)
	reuse, incr := fo.IncrReuse()
	safe := fo.Safe()
	returnOpOpt(fo)

	var ok bool
	switch {
	case reuse != nil:
		dest, ok = reuse.(*Dense)
	case !safe:
		dest, ok = operands[0].(*Dense)
	}
	if !ok || !dest.RequiresIterator() || dest.IsMasked() || !dest.IsNativelyAccessible() || dest.Shape().TotalSize() < minPacked {
		return nil, false
	}
	for _, operand := range operands {
		t, ok := operand.(*Dense)
		if !ok || t.IsMasked() || !t.IsNativelyAccessible() || t.t != dest.t || !t.Shape().Eq(dest.Shape()) {
			return nil, false
		}
	}
	return dest, incr
}

// writeTo writes the result of op to dest, or adds it to dest if incr is true. op has to allocate its result if it is called
// without options.
func writeTo(dest *Dense, incr bool, op func(opts ...FuncOpt) (Tensor, error)) (Tensor, error) {
	var opts []FuncOpt
	if incr {
		sum := New(Of(dest.t), WithShape(dest.Shape().Clone()...))
		if _, err := copyDenseIter(sum, dest, nil, nil); err != nil {
			return nil, err
		}
		opts = append(opts, WithIncr(sum))
	}
	result, err := op(opts...)
	if result == nil {
		return nil, err
	}
	if result.Dtype() != dest.t {
		return nil, errors.Errorf(dtypeMismatch, dest.t, result.Dtype())
	}
	if _, copyErr := copyDenseIter(dest, result.(DenseTensor), nil, nil); err == nil {
		err = copyErr
	}
	return dest, err
}

// isTwo returns true if x is the number 2 as a float.
func isTwo(x interface{}) bool {
	switch v := x.(type) {
	case float32:
		return v == 2
	case float64:
		return v == 2
	}
	return false
}
