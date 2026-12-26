package tensor

import (
	"fmt"
	"math"
	"reflect"
	"testing"
)

// The property tests check what has to be true for every tensor, instead of the results for a few of them:
//
//   - The result does not depend on the layout of the operands, nor on where it is written to.
//   - Nothing else changes: not the operands, not their shapes, and not the other elements of the tensors that they are
//     slices of.
//   - Operations return errors instead of panicking, and they do so for every layout.
//   - Results that are related in a known way are, such as (a·b)ᵀ and bᵀ·aᵀ.
//
// Every check reads its choices from bytes. The usual tests run every check with the same pseudorandom bytes each time, and
// the fuzz tests look for other bytes that make a check fail:
//
//	go test -run TestProperty .                                   # the usual tests
//	PROPERTY_SEED=2 PROPERTY_INPUTS=100000 go test -run TestProperty .   # more, and other inputs
//	go test -run '^$' -fuzz FuzzViews -fuzztime 1m .              # the fuzz test of one check
//
// The bugs that they found, and that are not fixed yet, are in property_known_bugs_test.go.

// choices makes choices with the bytes of an input. When there are no more bytes it always chooses the first option, which
// is the simplest one, so that short inputs make simple tensors.
type choices struct{ data []byte }

func (c *choices) intn(n int) int {
	if len(c.data) == 0 || n <= 1 {
		return 0
	}
	x := int(c.data[0])
	c.data = c.data[1:]
	return x % n
}

func (c *choices) bool() bool { return c.intn(2) == 1 }

// oneIn is true for one of n choices. It is false when there are no more bytes.
func (c *choices) oneIn(n int) bool { return c.intn(n) == n-1 }

func (c *choices) perm(n int) []int {
	p := make([]int, n)
	for i := range p {
		p[i] = i
	}
	for i := 0; i < n-1; i++ {
		j := i + c.intn(n-i)
		p[i], p[j] = p[j], p[i]
	}
	return p
}

// shape chooses a shape with the given number of dimensions. Sizes of 0 and 1 are chosen on purpose, as they are often
// special cases.
func (c *choices) shape(dims int) Shape {
	s := make(Shape, dims)
	for i := range s {
		s[i] = []int{2, 3, 1, 4, 5, 0}[c.intn(6)]
	}
	return s
}

// edgeValues are values that are likely to be handled in a wrong way.
func edgeValues(dt Dtype) []interface{} {
	switch dt {
	case Float64:
		return []interface{}{0.0, 1.0, -1.0, 2.5, -3.0, math.Copysign(0, -1), math.NaN(), math.Inf(1), math.Inf(-1),
			math.MaxFloat64, -math.MaxFloat64, math.SmallestNonzeroFloat64, 1e-300, float64(1<<53 + 1)}
	case Float32:
		return []interface{}{float32(0), float32(1), float32(-1), float32(2.5), float32(-3), float32(math.Copysign(0, -1)),
			float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.MaxFloat32),
			float32(-math.MaxFloat32), float32(math.SmallestNonzeroFloat32), float32(1<<24 + 2)}
	case Int:
		return []interface{}{0, 1, -1, 2, -3, 7, math.MaxInt, math.MinInt}
	case Int8:
		return []interface{}{int8(0), int8(1), int8(-1), int8(2), int8(-3), int8(7), int8(math.MaxInt8), int8(math.MinInt8)}
	case Int32:
		return []interface{}{int32(0), int32(1), int32(-1), int32(2), int32(-3), int32(math.MaxInt32), int32(math.MinInt32)}
	case Int64:
		return []interface{}{int64(0), int64(1), int64(-1), int64(2), int64(-3), int64(math.MaxInt64), int64(math.MinInt64)}
	case Uint8:
		return []interface{}{uint8(0), uint8(1), uint8(2), uint8(3), uint8(math.MaxInt8), uint8(math.MaxUint8)}
	case Uint64:
		return []interface{}{uint64(0), uint64(1), uint64(2), uint64(3), uint64(math.MaxInt64), uint64(math.MaxUint64)}
	case Complex128:
		return []interface{}{0i, 1 + 0i, 1i, -2 + 3i, complex(math.Inf(1), 0), complex(math.NaN(), 1)}
	case Bool:
		return []interface{}{false, true}
	case String:
		return []interface{}{"", "a", "bc", "\x00", "日本", "a longer string, with a comma and \"quotes\""}
	}
	panic(fmt.Sprintf("no edge values for %v", dt))
}

// smallValues are integers. The sum of some of their products is the same in any order, so results can be compared exactly.
func smallValues(dt Dtype) []interface{} {
	if dt == Complex128 {
		return []interface{}{0i, 1 + 0i, 1i, -2 + 3i, 4 - 1i}
	}
	var vals []interface{}
	for _, x := range []int{0, 1, 2, 3, 4, 5} {
		vals = append(vals, reflect.ValueOf(x).Convert(dt.Type).Interface())
	}
	if k := dt.Kind(); k != reflect.Uint8 && k != reflect.Uint64 {
		for _, x := range []int{-1, -2, -3} {
			vals = append(vals, reflect.ValueOf(x).Convert(dt.Type).Interface())
		}
	}
	return vals
}

// model has the elements of a tensor in row-major order. The results of the operations on tensors are compared with it.
type model struct {
	dt    Dtype
	shape Shape
	vals  []interface{}
	mask  []bool // nil if the tensor has no mask
}

func (c *choices) model(dt Dtype, shape Shape, values []interface{}, masked bool) model {
	m := model{dt: dt, shape: shape.Clone(), vals: make([]interface{}, shape.TotalSize())}
	if masked {
		m.mask = make([]bool, len(m.vals))
	}
	for i := range m.vals {
		m.vals[i] = values[c.intn(len(values))]
		if masked {
			m.mask[i] = c.oneIn(3)
		}
	}
	return m
}

func (m model) isMasked(i int) bool { return m.mask != nil && m.mask[i] }

func (m model) String() string {
	s := fmt.Sprintf("%v tensor of shape %v: %v", m.dt, m.shape, m.vals)
	if m.mask != nil {
		s += fmt.Sprintf(", mask %v", m.mask)
	}
	return s
}

// coordsOf returns the coordinates of the i-th element of a tensor in row-major order.
func coordsOf(shape Shape, i int) []int {
	coords := make([]int, len(shape))
	for d := len(shape) - 1; d >= 0; d-- {
		coords[d] = i % shape[d]
		i /= shape[d]
	}
	return coords
}

// indexOf is the inverse of coordsOf.
func indexOf(shape Shape, coords []int) int {
	i := 0
	for d, x := range coords {
		i = i*shape[d] + x
	}
	return i
}

// placed is a tensor that was made from a model. It can be a slice of a larger tensor, of which it knows all elements.
type placed struct {
	*Dense
	layout string

	parent    *Dense
	positions map[int]bool // of the elements of the tensor in the memory of the parent

	// how the tensors were before the operation
	memory  reflect.Value
	mask    []bool
	shape   Shape
	strides []int
	order   DataOrder
}

// place makes a tensor with the elements of a model. The layout is a choice, and everything else about the tensor is not:
// the parent can have either data order, axes with gaps, and axes in another order.
//
// It writes to the memory directly, so that it does not depend on the functions that are tested.
func (c *choices) place(t testing.TB, m model) *placed {
	dims := len(m.shape)
	colMajor := c.bool()
	kind := 0
	if len(m.vals) > 1 { // slices with a single element are scalars
		kind = c.intn(4)
	}
	isSlice, isTransposed := kind&1 != 0, kind&2 != 0 && dims > 1

	perm := make([]int, dims) // axis i of the parent is axis perm[i] of the tensor
	for i := range perm {
		perm[i] = i
	}
	if isTransposed {
		perm = c.perm(dims)
	}

	parentShape := make(Shape, dims)
	starts, steps, slices := make([]int, dims), make([]int, dims), make([]Slice, dims)
	for i := range parentShape {
		n := m.shape[perm[i]]
		parentShape[i], steps[i] = n, 1
		if isSlice && n > 1 { // axes of size 1 are dropped if they are sliced
			starts[i], steps[i] = c.intn(3), 1+c.intn(3)
			end := starts[i] + (n-1)*steps[i] + 1
			parentShape[i] = end + c.intn(3)
			if starts[i] != 0 || end != parentShape[i] || steps[i] != 1 || c.bool() {
				slices[i] = makeRS(starts[i], end, steps[i])
			}
		}
	}
	// an axis that is not in the slice, such as in the column of a matrix
	extra := -1
	if isSlice && c.bool() {
		extra = c.intn(dims + 1)
		insert := func(a []int, x int) []int { return append(a[:extra:extra], append([]int{x}, a[extra:]...)...) }
		parentShape = insert(parentShape, 3)
		starts, steps = insert(starts, 1), insert(steps, 1)
		slices = append(slices[:extra:extra], append([]Slice{ss(1)}, slices[extra:]...)...)
	}

	opts := []ConsOpt{WithShape(parentShape...), Of(m.dt)}
	if colMajor {
		opts = append(opts, AsFortran(nil))
	}
	parent := New(opts...)
	if m.mask != nil {
		parent.mask = make([]bool, parent.len())
	}
	p := &placed{parent: parent, positions: map[int]bool{}}
	memory := reflect.Value{}
	if parentShape.TotalSize() > 0 {
		if parentShape.IsScalar() {
			memory = reflect.MakeSlice(reflect.SliceOf(m.dt.Type), 1, 1)
			memory.Index(0).Set(reflect.ValueOf(m.vals[0]))
			parent = New(FromScalar(m.vals[0]))
			if m.mask != nil {
				parent.mask = append([]bool{}, m.mask...)
			}
			p.parent = parent
		} else {
			memory = reflect.ValueOf(parent.Data())
			outside := reflect.ValueOf(otherValue(m.dt))
			for i := 0; i < memory.Len(); i++ {
				memory.Index(i).Set(outside)
			}
		}
	}

	parentStrides := make([]int, len(parentShape))
	stride := 1
	for i := range parentStrides {
		d := len(parentStrides) - 1 - i
		if colMajor {
			d = i
		}
		parentStrides[d] = stride
		stride *= parentShape[d]
	}
	if !parentShape.IsScalar() {
		for i, x := range m.vals {
			coords := coordsOf(m.shape, i)
			position := 0
			for d, axis := 0, 0; d < len(parentShape); d++ {
				if d == extra {
					position += starts[d] * parentStrides[d]
					continue
				}
				position += (starts[d] + coords[perm[axis]]*steps[d]) * parentStrides[d]
				axis++
			}
			memory.Index(position).Set(reflect.ValueOf(x))
			if m.mask != nil {
				parent.mask[position] = m.mask[i]
			}
			p.positions[position] = true
		}
	} else {
		p.positions[0] = true
	}

	p.Dense = parent
	if isSlice {
		view, err := parent.Slice(slices...)
		if err != nil {
			t.Fatalf("cannot slice a tensor of shape %v with %v: %v", parentShape, slices, err)
		}
		p.Dense = view.(*Dense)
	}
	if isTransposed {
		// the axes of the tensor in the order of the parent
		axes := make([]int, dims)
		for i, axis := range perm {
			axes[axis] = i
		}
		if err := p.Dense.T(axes...); err != nil {
			if _, ok := err.(NoOpError); !ok {
				t.Fatalf("cannot transpose %v with %v: %v", p.Shape(), axes, err)
			}
		}
	}
	p.layout = fmt.Sprintf("parent %v, column-major %v, slices %v, axes %v", parentShape, colMajor, slices, perm)
	if isTransposed && !isSlice && c.oneIn(3) {
		// The transpose of a copy is undone, which leaves the strides of the transposed parent. The copy is not a slice, so
		// all of its elements belong to it.
		restored, err := p.Dense.SafeT()
		if err == nil {
			err = restored.T()
		}
		if err != nil {
			t.Fatalf("cannot transpose %v twice: %v", p.Shape(), err)
		}
		p.Dense, p.parent = restored, restored
		p.layout += ", copied and transposed twice"
	}
	if !p.Shape().Eq(m.shape) {
		t.Fatalf("expected a tensor of shape %v, got %v (%v)", m.shape, p.Shape(), p.layout)
	}
	p.remember()
	return p
}

// otherValue is the value of the elements that are not in a slice.
func otherValue(dt Dtype) interface{} {
	switch dt {
	case String:
		return "outside"
	case Bool:
		return true
	case Complex128:
		return 77 + 7i
	}
	return reflect.ValueOf(77).Convert(dt.Type).Interface()
}

func memoryOf(T *Dense) reflect.Value {
	if T.Shape().IsScalar() {
		s := reflect.MakeSlice(reflect.SliceOf(T.Dtype().Type), 1, 1)
		s.Index(0).Set(reflect.ValueOf(T.ScalarValue()))
		return s
	}
	data := reflect.ValueOf(T.Data())
	s := reflect.MakeSlice(data.Type(), data.Len(), data.Len())
	reflect.Copy(s, data)
	return s
}

func (p *placed) remember() {
	p.memory = memoryOf(p.parent)
	p.mask = append([]bool{}, p.parent.mask...)
	p.shape, p.strides, p.order = p.Shape().Clone(), append([]int{}, p.Strides()...), p.DataOrder()
}

// changes returns what an operation changed although it should not have. The elements of the tensor can change if the result
// is written to it, but the other elements of its parent cannot.
func (p *placed) changes(isResult bool) error {
	memory := memoryOf(p.parent)
	if memory.Len() != p.memory.Len() {
		return fmt.Errorf("the size of the memory changed from %d to %d", p.memory.Len(), memory.Len())
	}
	for i := 0; i < memory.Len(); i++ {
		if isResult && p.positions[i] {
			continue
		}
		if was, is := p.memory.Index(i).Interface(), memory.Index(i).Interface(); !sameValue(was, is, 0) {
			where := "of the tensor"
			if !p.positions[i] {
				where = "outside of the slice"
			}
			return fmt.Errorf("an element %v changed from %v to %v, at %d in memory", where, was, is, i)
		}
	}
	if isResult {
		return nil // it can be reshaped, or get a mask
	}
	if !p.Shape().Eq(p.shape) || !reflect.DeepEqual(append([]int{}, p.Strides()...), p.strides) || p.DataOrder() != p.order {
		return fmt.Errorf("the layout changed from %v, %v, %v to %v, %v, %v", p.shape, p.strides, p.order, p.Shape(), p.Strides(), p.DataOrder())
	}
	if !reflect.DeepEqual(append([]bool{}, p.parent.mask...), p.mask) {
		return fmt.Errorf("the mask changed from %v to %v", p.mask, p.parent.mask)
	}
	return nil
}

// sameValue compares two elements. NaNs are equal. The tolerance is relative, and only for floating point numbers.
func sameValue(a, b interface{}, tolerance float64) bool {
	near := func(x, y float64) bool {
		if x == y || math.IsNaN(x) && math.IsNaN(y) {
			return true
		}
		return math.Abs(x-y) <= tolerance*math.Max(math.Abs(x), math.Abs(y))
	}
	switch x := a.(type) {
	case float64:
		y, ok := b.(float64)
		return ok && near(x, y)
	case float32:
		y, ok := b.(float32)
		return ok && near(float64(x), float64(y))
	case complex128:
		y, ok := b.(complex128)
		return ok && near(real(x), real(y)) && near(imag(x), imag(y))
	}
	return a == b
}

// compare returns how a tensor differs from a model. The values of masked elements are not compared, only that they are
// masked.
func compare(got Tensor, want model, tolerance float64) error {
	T, ok := got.(*Dense)
	if !ok || T == nil {
		return fmt.Errorf("expected a *Dense, got %T", got)
	}
	if !T.Shape().Eq(want.shape) {
		return fmt.Errorf("want shape %v, got %v", want.shape, T.Shape())
	}
	if T.Dtype() != want.dt {
		return fmt.Errorf("want type %v, got %v", want.dt, T.Dtype())
	}
	for i, w := range want.vals {
		var x interface{}
		var masked bool
		if want.shape.IsScalar() {
			x, masked = T.ScalarValue(), T.IsMasked() && T.mask[0]
		} else {
			coords := coordsOf(want.shape, i)
			var err error
			if x, err = T.At(coords...); err != nil {
				return err
			}
			if T.IsMasked() {
				if masked, err = T.MaskAt(coords...); err != nil {
					return err
				}
			}
		}
		if masked != want.isMasked(i) {
			return fmt.Errorf("element %d: want masked=%v, got %v", i, want.isMasked(i), masked)
		}
		if !masked && !sameValue(w, x, tolerance) {
			return fmt.Errorf("element %d: want %v, got %v\nwant %v\ngot  %v", i, w, x, want.vals, elementsOf(T))
		}
	}
	return nil
}

func elementsOf(T *Dense) []interface{} {
	if T.Shape().IsScalar() {
		return []interface{}{T.ScalarValue()}
	}
	vals := make([]interface{}, T.Shape().TotalSize())
	for i := range vals {
		vals[i], _ = T.At(coordsOf(T.Shape(), i)...)
	}
	return vals
}

// catchPanic calls an operation, and returns the value it panicked with as an error.
func catchPanic(f func() (Tensor, error)) (retVal Tensor, err, panicked error) {
	defer func() {
		if r := recover(); r != nil {
			panicked = fmt.Errorf("panic: %v", r)
		}
	}()
	retVal, err = f()
	return
}
