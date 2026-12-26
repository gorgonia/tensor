package tensor

import (
	"fmt"
	"unsafe"

	"github.com/pkg/errors"
	"gorgonia.org/tensor/internal/storage"
)

const (
	maskCompEvery int = 8
)

// Dense represents a dense tensor - this is the most common form of tensors. It can be used to represent vectors, matrices.. etc
type Dense struct {
	AP
	array

	flag MemoryFlag
	e    Engine         // execution engine for the *Dense
	oe   standardEngine // optimized engine

	// backup AP. When a transpose is done, the old *AP is backed up here, for easy untransposes
	old           AP
	transposeWith []int

	// if viewOf != nil, then this *Dense is a view.
	viewOf uintptr

	mask       []bool // mask slice can be used to identify missing or invalid values. len(mask)<=len(v)
	maskIsSoft bool
}

// NewDense creates a new *Dense. It tries its best to get from the tensor pool.
func NewDense(dt Dtype, shape Shape, opts ...ConsOpt) *Dense {
	return recycledDense(dt, shape, opts...)
}

func recycledDense(dt Dtype, shape Shape, opts ...ConsOpt) (retVal *Dense) {
	retVal = recycledDenseNoFix(dt, shape, opts...)
	retVal.fix()
	if err := retVal.sanity(); err != nil {
		panic(err)
	}
	return
}

func recycledDenseNoFix(dt Dtype, shape Shape, opts ...ConsOpt) (retVal *Dense) {
	//	size := shape.TotalSize()
	//if shape.IsScalar() {
	//	size = 1
	//}
	retVal = borrowDense()
	retVal.array.t = dt
	retVal.AP.zeroWithDims(shape.Dims())

	for _, opt := range opts {
		opt(retVal)
	}
	retVal.setShape(shape...)
	return
}

func (t *Dense) fromSlice(x interface{}) {
	t.array.Header.Raw = nil // GC anything else
	t.array.fromSlice(x)
}

func (t *Dense) addMask(mask []bool) {
	l := len(mask)
	if l > 0 && l != t.len() {
		panic("Mask is not same length as data")
	}
	t.mask = mask
}

func (t *Dense) makeArray(size int) {
	switch te := t.e.(type) {
	case NonStdEngine:
		t.flag = MakeMemoryFlag(t.flag, ManuallyManaged)
	case arrayMaker:
		te.makeArray(&t.array, t.t, size)
		return
	default:
	}

	memsize := calcMemSize(t.t, size)
	mem, err := t.e.Alloc(memsize)
	if err != nil {
		panic(err)
	}

	t.array.Raw = storage.FromMemory(mem.Uintptr(), uintptr(memsize))
	return
}

// Info returns the access pattern which explains how the data in the underlying array is accessed. This is mostly used for debugging.
func (t *Dense) Info() *AP { return &t.AP }

// Dtype returns the data type of the *Dense tensor.
func (t *Dense) Dtype() Dtype { return t.t }

// Data returns the underlying array. If the *Dense represents a scalar value, the scalar value is returned instead
func (t *Dense) Data() interface{} {
	if t.IsScalar() {
		return t.Get(0)
	}

	return t.array.Data()
}

// DataSize returns the size of the underlying array. Typically t.DataSize() == t.Shape().TotalSize()
func (t *Dense) DataSize() int {
	if t.IsScalar() {
		return 0 // DOUBLE CHECK
	}
	return t.array.Len()
}

// Engine returns the execution engine associated with this Tensor
func (t *Dense) Engine() Engine { return t.e }

// Reshape changes the shape of t in place. The new shape needs to have the same number of elements.
//
// A slice whose elements are not next to each other in memory still shares its memory with the original tensor if strides
// can describe the new shape, such as when axes of size 1 are added. Otherwise its elements are copied, and t does not
// share them with the original tensor any more. This is what the reshape function of PyTorch does.
func (t *Dense) Reshape(dims ...int) error {
	for _, d := range dims {
		if d < 0 {
			return errors.Errorf("Cannot reshape %v into %v, because sizes cannot be negative", t.Shape(), dims)
		}
	}
	if t.Shape().TotalSize() != Shape(dims).TotalSize() || Shape(dims).checkSize(1) != nil {
		return errors.Errorf("Cannot reshape %v into %v", t.Shape(), dims)
	}

	if !t.old.IsZero() {
		if err := t.Transpose(); err != nil {
			return err
		}
	}
	// The elements can be in another order than the shape says, even if there are no gaps between them. The copy of a slice of
	// a transposed tensor is an example
	inOrder := t.isInOrder()
	if t.viewOf != 0 && (t.o.IsNotContiguous() || !inOrder) {
		if strides, ok := reshapedStrides(t.Shape(), t.Strides(), dims, t.o.IsColMajor()); ok {
			t.AP = MakeAP(Shape(dims).Clone(), strides, t.o, t.Δ)
			return nil
		}
		// the memory between the elements belongs to another tensor, so they cannot be moved
		if err := t.pack(); err != nil {
			return err
		}
		t.viewOf = 0
	} else if !inOrder {
		if err := t.pack(); err != nil {
			return err
		}
	}
	if err := t.compact(); err != nil {
		return err
	}

	return t.reshape(dims...)
}

// reshapedStrides returns the strides with which the elements of a tensor can be used in another shape of the same size,
// without moving them. It returns false if there are no such strides.
func reshapedStrides(shape Shape, strides []int, dims []int, colMajor bool) ([]int, bool) {
	if Shape(dims).TotalSize() == 0 || len(strides) != len(shape) {
		return nil, false
	}
	// the i-th axis, starting with the one that changes the fastest
	at := func(i, n int) int {
		if colMajor {
			return i
		}
		return n - 1 - i
	}

	retVal := make([]int, len(dims))
	next := 0 // axis of dims
	for i := 0; i < len(shape); {
		// join axes, as long as the elements of the next one continue where the elements of this one end
		axis := at(i, len(shape))
		if i++; shape[axis] == 1 {
			continue
		}
		stride, size := strides[axis], shape[axis]
		for ; i < len(shape); i++ {
			axis = at(i, len(shape))
			if shape[axis] == 1 {
				continue
			}
			if strides[axis] != stride*size {
				break
			}
			size *= shape[axis]
		}
		// and split them into the new axes
		for used := 1; used < size; next++ {
			axis = at(next, len(dims))
			retVal[axis] = stride * used
			if used *= dims[axis]; size%used != 0 {
				return nil, false
			}
		}
	}
	for ; next < len(dims); next++ { // these have a size of 1
		retVal[at(next, len(dims))] = 1
	}
	return retVal, true
}

// compact removes the gaps between the elements of a tensor that is not a view. A copy of a non-contiguous view has the
// same layout as the view, so it has gaps too. This includes the results of operations on such a view.
func (t *Dense) compact() error {
	if t.viewOf != 0 || t.IsScalar() || t.len() == t.Shape().TotalSize() {
		return nil
	}
	return t.pack()
}

// pack copies the elements and the mask of t to new memory, in which there are no gaps between them.
func (t *Dense) pack() error {
	opts := []ConsOpt{Of(t.t), WithShape(t.Shape().Clone()...), WithEngine(t.e)}
	if t.o.IsColMajor() {
		opts = append(opts, AsFortran(nil))
	}
	retVal := New(opts...)
	var mask []bool
	if t.IsMasked() {
		mask = make([]bool, retVal.len())
		src, dst := newFlatIterator(&t.AP), newFlatIterator(&retVal.AP)
		for i, err := src.Next(); err == nil; i, err = src.Next() {
			j, err := dst.Next()
			if err != nil {
				return err
			}
			mask[j] = t.mask[i]
		}
	}
	// the elements are copied with iterators that do not skip the ones that are masked
	unmasked := *t
	unmasked.mask = nil
	if _, err := copyDenseIter(retVal, &unmasked, nil, nil); err != nil {
		return err
	}
	t.array = retVal.array
	t.AP = retVal.AP
	t.mask = mask
	return nil
}

func (t *Dense) reshape(dims ...int) error {
	t.setShape(dims...)
	return t.sanity()
}

func (t *Dense) unsqueeze(axis int) error {
	if axis > t.shape.Dims()+1 {
		return errors.Errorf("Cannot unsqueeze on axis %d when the tensor has shape %v", axis, t.shape)
	}
	t.shape = append(t.shape, 1)
	copy(t.shape[axis+1:], t.shape[axis:])
	t.shape[axis] = 1

	t.strides = append(t.strides, 1)
	copy(t.strides[axis+1:], t.strides[axis:])

	return nil
}

// ScalarValue returns the scalar value of a *Tensor,
// IF and ONLY IF it's a Tensor representation of a scalar value.
// This is required because operations like a (vec · vec) would return a scalar value.
// I didn't want to return interface{} for all the API methods, so the next best solution is to
// wrap the scalar value in a *Tensor
func (t *Dense) ScalarValue() interface{} {
	if !t.IsScalar() {
		panic(fmt.Sprintf("ScalarValue only works when the Tensor is a representation of a scalar value. The value of the tensor is %v", t))
	}

	return t.Get(0)
}

// IsView indicates if the Tensor is a view of another (typically from slicing)
func (t *Dense) IsView() bool {
	return t.viewOf != 0
}

// IsMaterializeable indicates if the Tensor is materializable - if it has either gone through some transforms or slicing
func (t *Dense) IsMaterializable() bool {
	return t.viewOf != 0 || !t.old.IsZero()
}

// IsManuallyManaged returns true if the memory associated with this *Dense is manually managed (by the user)
func (t *Dense) IsManuallyManaged() bool { return t.flag.manuallyManaged() }

// IsNativelyAccessible checks if the pointers are accessible by Go
func (t *Dense) IsNativelyAccessible() bool { return t.flag.nativelyAccessible() }

// Clone clones a *Dense. It creates a copy of the data, and the underlying array will be allocated
func (t *Dense) Clone() interface{} {
	if t.e != nil {
		retVal := new(Dense)
		t.AP.CloneTo(&retVal.AP)
		retVal.t = t.t
		retVal.e = t.e
		retVal.oe = t.oe
		retVal.flag = t.flag
		if _, ok := t.e.(arrayMaker); ok {
			retVal.flag &^= ManuallyManaged // the engine uses memory that Go manages
		}
		retVal.maskIsSoft = t.maskIsSoft
		retVal.makeArray(t.Len())

		if !t.old.IsZero() {
			t.old.CloneTo(&retVal.old)
			retVal.transposeWith = append([]int(nil), t.transposeWith...)
		}
		copyDense(retVal, t)
		retVal.lock()

		return retVal
	}
	panic("Unreachable: No engine")
}

// IsMasked indicates whether tensor is masked
func (t *Dense) IsMasked() bool { return t.mask != nil && len(t.mask) == t.len() }

// MaskFromDense adds a mask slice to tensor by XORing dense arguments' masks
func (t *Dense) MaskFromDense(tts ...*Dense) {
	hasMask := BorrowBools(len(tts))
	defer ReturnBools(hasMask)

	numMasked := 0
	var masked = false

	for i, tt := range tts {
		if tt != nil {
			hasMask[i] = tt.IsMasked()
			masked = masked || hasMask[i]
			if hasMask[i] {
				numMasked++
			}
		}
	}
	if numMasked < 1 {
		return
	}

	//Only make mask if none already. This way one of the tts can be t itself

	if !t.IsMasked() {
		t.makeMask()
	}

	for i, tt := range tts {
		if tt != nil {
			n := len(tt.mask)
			if hasMask[i] {
				if tt != t && t.Shape().Eq(tt.Shape()) && !sameInts(t.Strides(), tt.Strides()) {
					// the same element is at another position in each mask
					orMaskIter(t.mask, tt.mask, newFlatIterator(&t.AP), newFlatIterator(&tt.AP))
					continue
				}
				for j := range t.mask {
					t.mask[j] = t.mask[j] || tt.mask[j%n]
				}
			}
		}
	}
}

// Private methods

func (t *Dense) cap() int       { return t.array.Cap() }
func (t *Dense) len() int       { return t.array.Len() } // exactly the same as DataSize
func (t *Dense) arr() array     { return t.array }
func (t *Dense) arrPtr() *array { return &t.array }

func (t *Dense) setShape(s ...int) {
	t.unlock()
	t.SetShape(s...)
	t.lock()
	return
}

func (t *Dense) setAP(ap *AP) { t.AP = *ap }

func (t *Dense) fix() {
	if t.e == nil {
		t.e = StdEng{}
	}

	if oe, ok := t.e.(standardEngine); ok {
		t.oe = oe
	}

	switch {
	case t.IsScalar() && t.array.Header.Raw == nil:
		t.makeArray(1)
	case t.Shape() == nil && t.array.Header.Raw != nil:
		size := t.Len()
		if size == 1 {
			t.SetShape() // scalar
		} else {
			t.SetShape(size) // vector
		}
	case t.array.Header.Raw == nil && t.t != Dtype{}:
		size := t.Shape().TotalSize()
		t.makeArray(size)

	}
	if len(t.mask) != t.len() {
		t.mask = t.mask[:0]
	}
	t.lock() // don't put this in a defer - if t.array.Ptr == nil and t.Shape() == nil. then leave it unlocked
}

// makeMask adds a mask slice to tensor if required
func (t *Dense) makeMask() {
	size := t.len() // for a view, this includes the gaps between its elements
	if cap(t.mask) < size {
		t.mask = make([]bool, size)
	}
	t.mask = t.mask[:size]
	memsetBools(t.mask, false)
}

// sanity is a function that sanity checks that a tensor is correct.
func (t *Dense) sanity() error {
	if !t.AP.IsZero() && t.Shape() == nil && t.array.Header.Raw == nil {
		return errors.New(emptyTensor)
	}

	if err := t.Shape().checkSize(1); err != nil {
		return errors.Wrap(err, "sanity check failed")
	}
	size := t.Len()
	expected := t.Size()
	if t.viewOf == 0 && size != expected && !t.IsScalar() {
		return errors.Wrap(errors.Errorf(shapeMismatch, t.Shape(), size), "sanity check failed")
	}

	// TODO: sanity check for views
	return nil
}

// isTransposed returns true if the *Dense holds a transposed array.
func (t *Dense) isTransposed() bool { return t.old.IsZero() }

// oshape returns the original shape
func (t *Dense) oshape() Shape {
	if !t.old.IsZero() {
		return t.old.Shape()
	}
	return t.Shape()
}

// ostrides returns the original strides
func (t *Dense) ostrides() []int {
	if !t.old.IsZero() {
		return t.old.Strides()
	}
	return t.Strides()
}

// ShallowClone clones the *Dense without making a copy of the underlying array
func (t *Dense) ShallowClone() *Dense {
	retVal := borrowDense()
	retVal.e = t.e
	retVal.oe = t.oe
	t.AP.CloneTo(&retVal.AP)
	retVal.flag = t.flag
	retVal.array = t.array

	if !t.old.IsZero() {
		// both tensors return these to a pool, so they cannot share them
		t.old.CloneTo(&retVal.old)
		retVal.transposeWith = append([]int(nil), t.transposeWith...)
	}
	retVal.viewOf = t.viewOf
	retVal.mask = t.mask
	retVal.maskIsSoft = t.maskIsSoft
	return retVal
}

func (t *Dense) oldAP() *AP           { return &t.old }
func (t *Dense) setOldAP(ap *AP)      { t.old = *ap }
func (t *Dense) transposeAxes() []int { return t.transposeWith }

//go:nocheckptr
func (t *Dense) parentTensor() *Dense {
	if t.viewOf != 0 {
		return (*Dense)(unsafe.Pointer(t.viewOf))
	}
	return nil
}

func (t *Dense) setParentTensor(d *Dense) {
	if d == nil {
		t.viewOf = 0
		return
	}
	t.viewOf = uintptr(unsafe.Pointer(d))
}

/* ------ Mask operations */

//ResetMask fills the mask with either false, or the provided boolean value
func (t *Dense) ResetMask(val ...bool) error {
	if !t.IsMasked() {
		t.makeMask()
	}
	var fillValue = false
	if len(val) > 0 {
		fillValue = val[0]
	}
	if t.IsMaterializable() {
		// the mask of a view can have elements that are not part of it
		it := newFlatIterator(&t.AP)
		for i, err := it.Next(); err == nil; i, err = it.Next() {
			t.mask[i] = fillValue
		}
		return nil
	}
	memsetBools(t.mask, fillValue)
	return nil
}

// HardenMask forces the mask to hard. If mask is hard, then true mask values can not be unset
func (t *Dense) HardenMask() bool {
	t.maskIsSoft = false
	return t.maskIsSoft
}

// SoftenMask forces the mask to soft
func (t *Dense) SoftenMask() bool {
	t.maskIsSoft = true
	return t.maskIsSoft
}

// fillMask sets the elements of a mask whose values in a slice are not 0. Additional values are ignored.
func fillMask(mask []bool, x interface{}) {
	n := len(mask)
	switch m := x.(type) {
	case []bool:
		copy(mask, m)
		return
	case []int:
		for i, v := range m {
			if i >= n {
				return
			}
			if v != 0 {
				mask[i] = true
			}
		}
	case []int8:
		for i, v := range m {
			if i >= n {
				return
			}
			if v != 0 {
				mask[i] = true
			}
		}
	case []int16:
		for i, v := range m {
			if i >= n {
				return
			}
			if v != 0 {
				mask[i] = true
			}
		}
	case []int32:
		for i, v := range m {
			if i >= n {
				return
			}
			if v != 0 {
				mask[i] = true
			}
		}
	case []int64:
		for i, v := range m {
			if i >= n {
				return
			}
			if v != 0 {
				mask[i] = true
			}
		}
	case []uint:
		for i, v := range m {
			if i >= n {
				return
			}
			if v != 0 {
				mask[i] = true
			}
		}
	case []byte:
		for i, v := range m {
			if i >= n {
				return
			}
			if v != 0 {
				mask[i] = true
			}
		}
	case []uint16:
		for i, v := range m {
			if i >= n {
				return
			}
			if v != 0 {
				mask[i] = true
			}
		}
	case []uint32:
		for i, v := range m {
			if i >= n {
				return
			}
			if v != 0 {
				mask[i] = true
			}
		}
	case []uint64:
		for i, v := range m {
			if i >= n {
				return
			}
			if v != 0 {
				mask[i] = true
			}
		}
	case []float32:
		for i, v := range m {
			if i >= n {
				return
			}
			if v != 0 {
				mask[i] = true
			}
		}
	case []float64:
		for i, v := range m {
			if i >= n {
				return
			}
			if v != 0 {
				mask[i] = true
			}
		}
	case []complex64:
		for i, v := range m {
			if i >= n {
				return
			}
			if v != 0 {
				mask[i] = true
			}
		}
	case []complex128:
		for i, v := range m {
			if i >= n {
				return
			}
			if v != 0 {
				mask[i] = true
			}
		}
	case []string:
		for i, v := range m {
			if i >= n {
				return
			}
			if v != "" {
				mask[i] = true
			}
		}
	default:
		return
	}
}

// Memset sets all the values in the *Dense tensor.
func (t *Dense) Memset(x interface{}) error {
	if !t.IsNativelyAccessible() {
		return errors.Errorf(inaccessibleData, t)
	}
	if t.IsMaterializable() {
		if ok, err := fillRuns(t, func(run array) error { return run.Memset(x) }); ok {
			return err
		}
		it := newFlatIterator(&t.AP)
		return t.array.memsetIter(x, it)
	}
	return t.array.Memset(x)
}

// Eq checks that any two things are equal. If the shapes are the same, but the strides are not the same, it's will still be considered the same
func (t *Dense) Eq(other interface{}) bool {
	if ot, ok := other.(*Dense); ok {
		if ot == t {
			return true
		}
		if t == nil || ot == nil {
			return false
		}
		if !t.Shape().Eq(ot.Shape()) {
			return false
		}

		if hasSameLayout(t, ot) {
			return t.array.Eq(&ot.array)
		}
		a, err := rowMajorElements(t)
		if err != nil {
			return false
		}
		b, err := rowMajorElements(ot)
		if err != nil {
			return false
		}
		return a.Eq(b)
	}
	return false
}

// hasSameLayout returns true if the elements of two tensors with the same shape are at the same places in their memory,
// and there is nothing else in it.
func hasSameLayout(a, b *Dense) bool {
	size := a.Shape().TotalSize()
	if a.len() != size || b.len() != size || len(a.strides) != len(b.strides) {
		return false
	}
	for i, stride := range a.strides {
		if stride != b.strides[i] {
			return false
		}
	}
	return true
}

// rowMajorElements returns a copy of the elements of t in row major order. The mask is ignored.
func rowMajorElements(t *Dense) (*array, error) {
	unmasked := *t
	unmasked.mask = nil
	retVal := New(Of(t.t), WithShape(t.Shape().Clone()...))
	if _, err := copyDenseIter(retVal, &unmasked, nil, nil); err != nil {
		return nil, err
	}
	return &retVal.array, nil
}

func (t *Dense) Zero() {
	if t.IsMasked() {
		t.ResetMask()
	}
	if t.IsMaterializable() {
		// the memory of a view can have elements that are not part of it
		if ok, _ := fillRuns(t, func(run array) error { run.Zero(); return nil }); ok {
			return
		}
		it := newFlatIterator(&t.AP)
		if err := t.zeroIter(it); err != nil {
			panic(err)
		}
		return
	}
	t.array.Zero()
}

func (t *Dense) Mask() []bool { return t.mask }

func (t *Dense) SetMask(mask []bool) {
	// if len(mask) != t.len() {
	// 	panic("Cannot set mask")
	// }
	t.mask = mask
}

func (t *Dense) slice(start, end int) {
	t.array = t.array.slice(start, end)
}

// RequiresIterator indicates if an iterator is required to read the data in *Dense in the correct fashion
func (t *Dense) RequiresIterator() bool {
	if t.len() == 1 {
		return false
	}
	// non continuous slice, transpose, or masked. If it's a slice and contiguous, then iterator is not required
	if !t.o.IsContiguous() || !t.old.IsZero() || t.IsMasked() {
		return true
	}
	return !t.isInOrder()
}

// isInOrder returns true if the elements are in memory in the data order of the tensor, without gaps between them. The data
// order is not enough to know: undoing the transpose of a copy of a transposed tensor restores strides that are permuted.
func (t *Dense) isInOrder() bool {
	if t.len() <= 1 || len(t.strides) != len(t.shape) {
		return true
	}
	return isContiguous(t.shape, t.strides, t.o)
}

func (t *Dense) Iterator() Iterator { return IteratorFromDense(t) }

func (t *Dense) standardEngine() standardEngine { return t.oe }
