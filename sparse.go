package tensor

import (
	"fmt"
	"reflect"
	"slices"
	"sort"

	"github.com/pkg/errors"
)

var (
	_ Sparse = &CS{}
)

// Sparse is a sparse tensor.
type Sparse interface {
	Tensor
	Densor
	NonZeroes() int // NonZeroes returns the number of nonzero values
}

// CS is a compressed sparse data structure. It can be used to represent both CSC and CSR sparse matrices.
// Refer to the individual creation functions for more information.
type CS struct {
	s Shape
	o DataOrder
	e Engine
	f MemoryFlag
	z interface{} // z is the "zero" value. Typically it's not used.

	indices []int
	indptr  []int

	array
}

// NewCSR creates a new Compressed Sparse Row matrix. If there is no WithShape option, the shape is the smallest one that has
// all the indices. It panics if the data is not a slice, or if the indices and the pointers don't match the data or the shape.
func NewCSR(indices, indptr []int, data interface{}, opts ...ConsOpt) *CS {
	t := new(CS)
	t.indices = indices
	t.indptr = indptr
	t.array = arrayFromSlice(data)
	t.o = NonContiguous
	t.e = StdEng{}

	for _, opt := range opts {
		opt(t)
	}
	t.checkNew()
	return t
}

// NewCSC creates a new Compressed Sparse Column matrix. If there is no WithShape option, the shape is the smallest one that has
// all the indices. It panics if the data is not a slice, or if the indices and the pointers don't match the data or the shape.
func NewCSC(indices, indptr []int, data interface{}, opts ...ConsOpt) *CS {
	t := new(CS)
	t.indices = indices
	t.indptr = indptr
	t.array = arrayFromSlice(data)
	t.o = MakeDataOrder(ColMajor, NonContiguous)
	t.e = StdEng{}

	for _, opt := range opts {
		opt(t)
	}
	t.checkNew()
	return t
}

// checkNew sets the shape if it is missing, and panics if the matrix is not valid.
func (t *CS) checkNew() {
	if len(t.indptr) == 0 && t.array.Len() == 0 {
		// all rows or columns are empty
		var major int
		if t.s.Dims() == 2 {
			major = t.s[0]
			if t.o.IsColMajor() {
				major = t.s[1]
			}
		}
		t.indptr = make([]int, MaxInt(major, 0)+1)
	}
	if t.s == nil {
		major, minor := MaxInt(len(t.indptr)-1, 0), 0
		for _, i := range t.indices {
			minor = MaxInt(minor, i+1)
		}
		if t.o.IsColMajor() {
			major, minor = minor, major
		}
		t.s = Shape{major, minor}
	}
	if err := t.checkIndices(); err != nil {
		panic(err)
	}
}

// CSRFromCoord creates a new Compressed Sparse Row matrix given the coordinates. The values of repeated coordinates are
// added up. The coordinates and the data are copied.
//
// It panics if the data is not a slice, if a coordinate is outside of the shape, or if there are repeated coordinates and
// the data has no numbers.
func CSRFromCoord(shape Shape, xs, ys []int, data interface{}) *CS {
	return csFromCoord(shape, xs, ys, data, NonContiguous)
}

// CSCFromCoord creates a new Compressed Sparse Column matrix given the coordinates. The values of repeated coordinates
// are added up. The coordinates and the data are copied.
//
// It panics if the data is not a slice, if a coordinate is outside of the shape, or if there are repeated coordinates and
// the data has no numbers.
func CSCFromCoord(shape Shape, xs, ys []int, data interface{}) *CS {
	return csFromCoord(shape, xs, ys, data, MakeDataOrder(ColMajor, NonContiguous))
}

func csFromCoord(shape Shape, xs, ys []int, data interface{}, o DataOrder) *CS {
	values := reflect.ValueOf(data)
	if values.Kind() != reflect.Slice {
		panic("Expected a slice")
	}
	if shape.Dims() != 2 {
		panic(fmt.Sprintf("Cannot create sparse matrix of shape %v: it needs two dimensions", shape))
	}
	if len(xs) != values.Len() || len(ys) != values.Len() {
		panic(fmt.Sprintf("Cannot create sparse matrix with %d values from %d row and %d column coordinates", values.Len(), len(xs), len(ys)))
	}
	for i, x := range xs {
		if x < 0 || ys[i] < 0 || x >= shape[0] || ys[i] >= shape[1] {
			panic("Cannot create sparse matrix where provided shape is smaller than the implied shape of the data")
		}
	}

	// major is the axis that is compressed
	major, minor, size := xs, ys, shape[0]
	if o.IsColMajor() {
		major, minor, size = ys, xs, shape[1]
	}
	order := make([]int, len(major))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(i, j int) bool {
		a, b := order[i], order[j]
		return major[a] < major[b] || major[a] == major[b] && minor[a] < minor[b]
	})

	indices := make([]int, 0, len(order))
	indptr := make([]int, size+1)
	sorted := reflect.MakeSlice(values.Type(), len(order), len(order))
	last := -1
	for _, at := range order {
		if last >= 0 && major[last] == major[at] && minor[last] == minor[at] {
			addValue(sorted.Index(len(indices)-1), values.Index(at))
			continue
		}
		sorted.Index(len(indices)).Set(values.Index(at))
		indices = append(indices, minor[at])
		indptr[major[at]+1]++
		last = at
	}
	for i := range indptr[1:] {
		indptr[i+1] += indptr[i]
	}

	return &CS{
		s:       shape.Clone(),
		o:       o,
		e:       StdEng{},
		indices: indices,
		indptr:  indptr,
		array:   arrayFromSlice(sorted.Slice(0, len(indices)).Interface()),
	}
}

// addValue adds v to sum. It panics if values of that type cannot be added.
func addValue(sum, v reflect.Value) {
	switch {
	case sum.CanInt():
		sum.SetInt(sum.Int() + v.Int())
	case sum.CanUint():
		sum.SetUint(sum.Uint() + v.Uint())
	case sum.CanFloat():
		sum.SetFloat(sum.Float() + v.Float())
	case sum.CanComplex():
		sum.SetComplex(sum.Complex() + v.Complex())
	default:
		panic(fmt.Sprintf("Cannot create sparse matrix of %v with repeated coordinates", sum.Type()))
	}
}

// coords returns the row and the column of every value.
func (t *CS) coords() (xs, ys []int) {
	major := make([]int, 0, len(t.indices))
	for i := 0; i < len(t.indptr)-1; i++ {
		for j := t.indptr[i]; j < t.indptr[i+1]; j++ {
			major = append(major, i)
		}
	}
	if t.o.IsColMajor() {
		return t.indices, major
	}
	return major, t.indices
}

// convert changes which axis is compressed.
func (t *CS) convert(o DataOrder) {
	xs, ys := t.coords()
	converted := csFromCoord(t.s, xs, ys, t.Data(), o)
	t.o, t.indices, t.indptr, t.array = converted.o, converted.indices, converted.indptr, converted.array
}

func (t *CS) Shape() Shape         { return t.s }
func (t *CS) Strides() []int       { return nil }
func (t *CS) Dtype() Dtype         { return t.t }
func (t *CS) Dims() int            { return 2 }
func (t *CS) Size() int            { return t.s.TotalSize() }
func (t *CS) DataSize() int        { return t.Len() }
func (t *CS) Engine() Engine       { return t.e }
func (t *CS) DataOrder() DataOrder { return t.o }

func (t *CS) Slice(...Slice) (View, error) {
	return nil, errors.Errorf("Slice for sparse tensors not implemented yet")
}

// At returns the value at the given coordinate. Negative coordinates count from the end, so -1 is the last element of
// an axis.
func (t *CS) At(coord ...int) (interface{}, error) {
	if len(coord) != t.Dims() {
		return nil, errors.Errorf("Expected coordinates to be of %d-dimensions. Got %v instead", t.Dims(), coord)
	}
	r, c, err := t.position(coord)
	if err != nil {
		return nil, err
	}
	if i, ok := t.at(r, c); ok {
		return t.Get(i), nil
	}
	if t.z == nil {
		return reflect.Zero(t.t.Type).Interface(), nil
	}
	return t.z, nil
}

func (t *CS) SetAt(v interface{}, coord ...int) error {
	if len(coord) != t.Dims() {
		return errors.Errorf("Expected coordinates to be of %d-dimensions. Got %v instead", t.Dims(), coord)
	}
	r, c, err := t.position(coord)
	if err != nil {
		return err
	}
	if i, ok := t.at(r, c); ok {
		return errors.Wrap(t.setValue(i, v), "SetAt()")
	}
	return errors.Errorf("Cannot set value in a compressed sparse matrix: Coordinate %v not found", coord)
}

// position returns the row and the column of a coordinate. Negative coordinates count from the end.
func (t *CS) position(coord []int) (r, c int, err error) {
	var positive [2]int
	for axis, x := range coord {
		size := t.s[axis]
		if x < -size || x >= size {
			return 0, 0, errors.Errorf(indexOOBAxis, x, axis, size)
		}
		if x < 0 {
			x += size
		}
		positive[axis] = x
	}
	return positive[0], positive[1], nil
}

func (t *CS) Reshape(...int) error { return errors.New("compressed sparse matrix cannot be reshaped") }

// T transposes the matrix. Concretely, it just changes a bit - the state goes from CSC to CSR, and vice versa.
func (t *CS) T(axes ...int) error {
	switch {
	case len(axes) == 0, len(axes) == 2 && axes[0] == 1 && axes[1] == 0:
	case len(axes) == 2 && axes[0] == 0 && axes[1] == 1:
		return nil // the axes stay where they are
	default:
		return errors.Errorf("Cannot transpose along axes %v", axes)
	}
	t.s[0], t.s[1] = t.s[1], t.s[0]
	t.o = t.o.toggleColMajor()
	t.o = MakeDataOrder(t.o, Transposed)
	return nil
}

// UT untransposes the CS
func (t *CS) UT() { t.T(); t.o = t.o.clearTransposed() }

// Transpose is a no-op. The data does not move
func (t *CS) Transpose() error { return nil }

func (t *CS) Apply(fn interface{}, opts ...FuncOpt) (Tensor, error) {
	return nil, errors.Errorf(methodNYI, "Apply", t)
}

func (t *CS) Eq(other interface{}) bool {
	if ot, ok := other.(*CS); ok {
		if t == ot {
			return true
		}

		if len(ot.indices) != len(t.indices) {
			return false
		}
		if len(ot.indptr) != len(t.indptr) {
			return false
		}
		if !t.s.Eq(ot.s) {
			return false
		}
		if !ot.o.HasSameOrder(t.o) {
			return false
		}
		for i, ind := range t.indices {
			if ot.indices[i] != ind {
				return false
			}
		}
		for i, ind := range t.indptr {
			if ot.indptr[i] != ind {
				return false
			}
		}
		return t.array.Eq(&ot.array)
	}
	return false
}

func (t *CS) Clone() interface{} {
	retVal := new(CS)
	retVal.s = t.s.Clone()
	retVal.o = t.o
	retVal.e = t.e
	retVal.indices = make([]int, len(t.indices))
	retVal.indptr = make([]int, len(t.indptr))
	copy(retVal.indices, t.indices)
	copy(retVal.indptr, t.indptr)
	retVal.array = makeArray(t.t, t.array.Len())
	copyArray(&retVal.array, &t.array)
	retVal.e = t.e
	return retVal
}

func (t *CS) IsScalar() bool           { return false }
func (t *CS) ScalarValue() interface{} { panic("Sparse Matrices cannot represent Scalar Values") }

func (t *CS) MemSize() uintptr { return uintptr(calcMemSize(t.t, t.array.Len())) }
func (t *CS) Uintptr() uintptr { return t.array.Uintptr() }

// NonZeroes returns the nonzeroes. In academic literature this is often written as NNZ.
func (t *CS) NonZeroes() int         { return t.Len() }
func (t *CS) RequiresIterator() bool { return true }
func (t *CS) Iterator() Iterator     { return NewFlatSparseIterator(t) }

func (t *CS) at(coord ...int) (int, bool) {
	var r, c int
	if t.o.IsColMajor() {
		r = coord[1]
		c = coord[0]
	} else {
		r = coord[0]
		c = coord[1]
	}

	for i := t.indptr[r]; i < t.indptr[r+1]; i++ {
		if t.indices[i] == c {
			return i, true
		}
	}
	return -1, false
}

// Dense creates a Dense tensor from the compressed one.
func (t *CS) Dense() *Dense {
	if t.e != nil && t.e != (StdEng{}) {
		// use
	}

	d := recycledDense(t.t, t.Shape().Clone(), WithEngine(t.e))
	if t.o.IsColMajor() {
		for i := 0; i < len(t.indptr)-1; i++ {
			for j := t.indptr[i]; j < t.indptr[i+1]; j++ {
				d.SetAt(t.Get(j), t.indices[j], i)
			}
		}
	} else {
		for i := 0; i < len(t.indptr)-1; i++ {
			for j := t.indptr[i]; j < t.indptr[i+1]; j++ {
				d.SetAt(t.Get(j), i, t.indices[j])
			}
		}
	}
	return d
}

// Other Accessors

func (t *CS) Indptr() []int {
	retVal := BorrowInts(len(t.indptr))
	copy(retVal, t.indptr)
	return retVal
}

func (t *CS) Indices() []int {
	retVal := BorrowInts(len(t.indices))
	copy(retVal, t.indices)
	return retVal
}

// AsCSR converts the matrix to a Compressed Sparse Row matrix, if it is not one already.
func (t *CS) AsCSR() {
	if t.o.IsRowMajor() {
		return
	}
	t.convert(NonContiguous)
}

// AsCSC converts the matrix to a Compressed Sparse Column matrix, if it is not one already.
func (t *CS) AsCSC() {
	if t.o.IsColMajor() {
		return
	}
	t.convert(MakeDataOrder(ColMajor, NonContiguous))
}

func (t *CS) IsNativelyAccessible() bool { return t.f.nativelyAccessible() }
func (t *CS) IsManuallyManaged() bool    { return t.f.manuallyManaged() }

func (t *CS) arr() array                     { return t.array }
func (t *CS) arrPtr() *array                 { return &t.array }
func (t *CS) standardEngine() standardEngine { return nil }

// tensorOp is an operation on one tensor.
type tensorOp func(a Tensor, opts ...FuncOpt) (Tensor, error)

var errSparseDest = errors.New("Cannot write the result to a sparse matrix, because it can have other nonzero elements")

// sparseUnary does an operation on a sparse matrix. keepsZeros indicates that the operation leaves zeros as they are. Then
// it is only done on the other values, and the result is sparse too, unless it is written to a dense tensor.
func sparseUnary(a *CS, keepsZeros bool, op tensorOp, opts ...FuncOpt) (Tensor, error) {
	reuse, unsafe := destinationOf(opts...)
	if !keepsZeros || reuse {
		if unsafe {
			return nil, errSparseDest
		}
		return op(a.Dense(), opts...)
	}
	if !unsafe {
		a = a.Clone().(*CS)
	}
	if _, err := op(a.values(), UseUnsafe()); err != nil {
		return nil, err
	}
	return a, nil
}

// sparseBinary is the equivalent of sparseUnary for an operation on two tensors, of which at least one is sparse.
// keepsZeros indicates that the result is zero where both operands are.
func sparseBinary(a, b Tensor, keepsZeros bool, op func(a, b Tensor, opts ...FuncOpt) (Tensor, error), opts ...FuncOpt) (Tensor, error) {
	as, aOK := a.(*CS)
	bs, bOK := b.(*CS)
	reuse, unsafe := destinationOf(opts...)
	if aOK && bOK && keepsZeros && !reuse {
		dest := as
		if !as.sameLayout(bs) {
			if dest, bs = withAllCoords(as, bs); unsafe && !as.sameLayout(dest) {
				return nil, errSparseDest
			}
		}
		if unsafe {
			dest = as
		} else if dest == as {
			dest = as.Clone().(*CS)
		}
		if _, err := op(dest.values(), bs.values(), UseUnsafe()); err != nil {
			return nil, err
		}
		return dest, nil
	}
	if aOK {
		if unsafe {
			return nil, errSparseDest
		}
		a = as.Dense()
	}
	if bOK {
		b = bs.Dense()
	}
	return op(a, b, opts...)
}

// destinationOf returns whether the result is written to another tensor, or to the first operand.
func destinationOf(opts ...FuncOpt) (reuse, unsafe bool) {
	if len(opts) == 0 {
		return false, false
	}
	fo := ParseFuncOpts(opts...)
	defer returnOpOpt(fo)
	t, _ := fo.IncrReuse()
	return t != nil, t == nil && !fo.Safe()
}

func isSparse(t Tensor) bool {
	_, ok := t.(*CS)
	return ok
}

// values returns a vector of the values. It shares the memory of the matrix.
func (t *CS) values() *Dense {
	return New(WithShape(t.array.Len()), WithBacking(t.Data()))
}

// sameLayout returns true if the values of both matrices are at the same coordinates, in the same order.
func (t *CS) sameLayout(other *CS) bool {
	return t.o.HasSameOrder(other.o) && slices.Equal(t.indices, other.indices) && slices.Equal(t.indptr, other.indptr)
}

// withAllCoords returns copies of both matrices that have the same layout, with values at all the coordinates of either.
func withAllCoords(a, b *CS) (*CS, *CS) {
	xs, ys := a.coords()
	bxs, bys := b.coords()
	xs, ys = slices.Concat(xs, bxs), slices.Concat(ys, bys)

	padded := func(t *CS, before int) *CS {
		values := reflect.ValueOf(t.Data())
		all := reflect.MakeSlice(values.Type(), len(xs), len(xs))
		reflect.Copy(all.Slice(before, len(xs)), values)
		retVal := csFromCoord(t.s, xs, ys, all.Interface(), a.o)
		retVal.e = t.e
		return retVal
	}
	return padded(a, 0), padded(b, len(a.indices))
}
