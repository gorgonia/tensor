package tensor

import (
	"fmt"
	"testing"
)

// The functions that change the model do what their counterparts do to tensors, one element at a time.

func (m model) pick(shape Shape, from func(coords []int) []int) model {
	r := model{dt: m.dt, shape: shape.Clone(), vals: make([]interface{}, shape.TotalSize())}
	if m.mask != nil {
		r.mask = make([]bool, len(r.vals))
	}
	for i := range r.vals {
		j := indexOf(m.shape, from(coordsOf(shape, i)))
		r.vals[i] = m.vals[j]
		if m.mask != nil {
			r.mask[i] = m.mask[j]
		}
	}
	return r
}

func (m model) transpose(axes []int) model {
	shape := make(Shape, len(axes))
	for i, axis := range axes {
		shape[i] = m.shape[axis]
	}
	return m.pick(shape, func(coords []int) []int {
		from := make([]int, len(axes))
		for i, axis := range axes {
			from[axis] = coords[i]
		}
		return from
	})
}

type modelSlice struct{ start, end, step int }

// slice drops the axes that have a size of 1 after they were sliced, like Slice does. An axis is not sliced if it is nil.
func (m model) slice(slices []*modelSlice) model {
	var kept []int
	var shape Shape
	for d, s := range slices {
		if s == nil {
			kept, shape = append(kept, d), append(shape, m.shape[d])
			continue
		}
		if n := (s.end - s.start + s.step - 1) / s.step; n != 1 {
			kept, shape = append(kept, d), append(shape, n)
		}
	}
	if shape.TotalSize() == 1 {
		shape, kept = Shape{}, nil // tensors with a single element are scalars
	}
	return m.pick(shape, func(coords []int) []int {
		from := make([]int, len(slices))
		for d, s := range slices {
			if s != nil {
				from[d] = s.start
			}
		}
		for i, d := range kept {
			if s := slices[d]; s != nil {
				from[d] += coords[i] * s.step
			} else {
				from[d] = coords[i]
			}
		}
		return from
	})
}

func (m model) reshape(shape Shape) model {
	m.shape = shape.Clone()
	return m
}

func (m model) repeat(axis, n int) model {
	shape := m.shape.Clone()
	shape[axis] *= n
	return m.pick(shape, func(coords []int) []int {
		from := append([]int{}, coords...)
		from[axis] /= n
		return from
	})
}

// joined returns the elements of several models along an axis, which is a new one for Stack.
func joined(axis int, stack bool, ms []model) model {
	shape := ms[0].shape.Clone()
	if stack {
		shape = append(shape[:axis:axis], append(Shape{len(ms)}, shape[axis:]...)...)
	} else {
		shape[axis] = 0
		for _, m := range ms {
			shape[axis] += m.shape[axis]
		}
	}
	r := model{dt: ms[0].dt, shape: shape, vals: make([]interface{}, shape.TotalSize())}
	for _, m := range ms {
		if m.mask != nil {
			r.mask = make([]bool, len(r.vals))
		}
	}
	for i := range r.vals {
		coords := coordsOf(shape, i)
		k := coords[axis]
		from := append([]int{}, coords...)
		if stack {
			from = append(from[:axis], from[axis+1:]...)
		} else {
			for k = 0; from[axis] >= ms[k].shape[axis]; k++ {
				from[axis] -= ms[k].shape[axis]
			}
		}
		j := indexOf(ms[k].shape, from)
		r.vals[i] = ms[k].vals[j]
		if r.mask != nil {
			r.mask[i] = ms[k].isMasked(j)
		}
	}
	return r
}

// factorsOf chooses a shape with n elements.
func (c *choices) shapeOf(n int) Shape {
	if n == 0 {
		return Shape{0, 2}
	}
	var shape Shape
	for n > 1 && len(shape) < 4 {
		var divisors []int
		for d := 2; d <= n; d++ {
			if n%d == 0 {
				divisors = append(divisors, d)
			}
		}
		d := divisors[c.intn(len(divisors))]
		shape = append(shape, d)
		n /= d
		if c.oneIn(4) {
			shape = append(shape, 1)
		}
	}
	if n > 1 || len(shape) == 0 {
		shape = append(shape, n)
	}
	return shape
}

var structureTypes = []Dtype{Float64, Int8, String, Bool, Complex128, Float32, Int}

// checkViews changes the shape of a tensor many times, in ways that do not copy it or that do, and compares it with the
// model every time.
func checkViews(t testing.TB, data []byte) {
	c := &choices{data}
	dt := structureTypes[c.intn(len(structureTypes))]
	m := c.model(dt, c.shape(1+c.intn(4)), edgeValues(dt), c.oneIn(3))
	if len(m.vals) > 300 {
		return
	}
	if dt == String && m.mask != nil && isKnown("masks of transposed strings") {
		return
	}
	p := c.place(t, m)
	T := p.Dense
	steps := fmt.Sprintf("%v (%v)", m, p.layout)
	for i := 0; i < 6 && len(c.data) > 0; i++ {
		dims := len(m.shape)
		if dims == 0 {
			return
		}
		var got Tensor
		var err, panicked error
		step := ""
		switch c.intn(9) {
		case 0:
			slices, modelSlices := make([]Slice, dims), make([]*modelSlice, dims)
			for d := range slices {
				n := m.shape[d]
				if n == 0 || c.oneIn(3) {
					continue
				}
				start := c.intn(n)
				s := &modelSlice{start, start + 1 + c.intn(n-start), 1 + c.intn(3)}
				if isKnown("slices with a single element and a step") {
					s.end -= (s.end - s.start - 1) % s.step // the end is right after the last element
				}
				modelSlices[d], slices[d] = s, makeRS(s.start, s.end, s.step)
			}
			step = fmt.Sprintf("Slice%v", slices)
			got, err, panicked = catchPanic(func() (Tensor, error) { return T.Slice(slices...) })
			m = m.slice(modelSlices)
		case 1:
			axes := c.perm(dims)
			step = fmt.Sprintf("T%v", axes)
			got, err, panicked = catchPanic(func() (Tensor, error) { return T, T.T(axes...) })
			if _, ok := err.(NoOpError); ok {
				err = nil
			}
			m = m.transpose(axes)
		case 2:
			axes := c.perm(dims)
			if m.shape.IsVector() && axes[0] == 0 && isKnown("T after a SafeT that does nothing") {
				continue
			}
			step = fmt.Sprintf("SafeT%v", axes)
			got, err, panicked = catchPanic(func() (Tensor, error) { return T.SafeT(axes...) })
			if _, ok := err.(NoOpError); ok {
				got, err = T, nil
			}
			m = m.transpose(axes)
		case 3:
			step = "Transpose()"
			got, err, panicked = catchPanic(func() (Tensor, error) { return T, T.Transpose() })
		case 4:
			step = "Clone"
			got, err, panicked = catchPanic(func() (Tensor, error) { return T.Clone().(*Dense), nil })
		case 5:
			step = "Materialize"
			got, err, panicked = catchPanic(func() (Tensor, error) { return T.Materialize(), nil })
		case 6:
			// column-major tensors are reshaped in the order of their memory
			_, err, panicked = catchPanic(func() (Tensor, error) { return T, T.Transpose() })
			isMoved := !isContiguous(T.Shape(), T.Strides(), T.DataOrder()) && isKnown("Reshape of transposed copies")
			if panicked == nil && err == nil && !isMoved && !T.DataOrder().IsColMajor() {
				shape := c.shapeOf(len(m.vals))
				if len(m.vals) == 0 {
					shape = append(m.shape.Clone(), 1)
				}
				step = fmt.Sprintf("Reshape%v", shape)
				got, err, panicked = catchPanic(func() (Tensor, error) { return T, T.Reshape(shape...) })
				m = m.reshape(shape)
			} else {
				step, got = "Transpose()", T
			}
		case 7:
			axes := c.perm(dims)
			step = fmt.Sprintf("Transpose%v", axes)
			got, err, panicked = catchPanic(func() (Tensor, error) { return Transpose(T, axes...) })
			if _, ok := err.(NoOpError); ok {
				got, err = T, nil
			}
			m = m.transpose(axes)
		case 8:
			step = "ShallowClone"
			got, err, panicked = catchPanic(func() (Tensor, error) { return T.ShallowClone(), nil })
		}
		steps += "\n" + step
		if panicked != nil {
			err = panicked
		}
		if err == nil {
			err = compare(got, m, 0)
		}
		if err != nil {
			t.Fatalf("%v\n%v", err, steps)
		}
		T = got.(*Dense)

		// everything that reads the elements has to agree
		if _, err, panicked = catchPanic(func() (Tensor, error) { return T, checkReaders(T, m) }); err != nil || panicked != nil {
			t.Fatalf("%v %v\n%v", err, panicked, steps)
		}
	}
	if err := (&placed{Dense: p.Dense, parent: p.parent, positions: p.positions, memory: p.memory}).changes(true); err != nil {
		t.Fatalf("%v\n%v", err, steps)
	}
}

// checkReaders compares the iterators with the model.
func checkReaders(T *Dense, m model) error {
	if m.shape.IsScalar() || T.IsMasked() {
		return nil
	}
	it := T.Iterator()
	memory := memoryOf(T)
	n := 0
	seen := map[int]bool{}
	for i, err := it.Start(); err == nil; i, err = it.Next() {
		if seen[i] {
			return fmt.Errorf("the iterator returned %d twice", i)
		}
		seen[i] = true
		if i < 0 || i >= memory.Len() {
			return fmt.Errorf("the iterator returned %d for a tensor with %d elements in memory", i, memory.Len())
		}
		n++
	}
	if n != len(m.vals) {
		return fmt.Errorf("the iterator returned %d elements, want %d", n, len(m.vals))
	}
	return nil
}

// checkRearranging checks the functions that make a new tensor of the elements of others.
func checkRearranging(t testing.TB, data []byte) {
	c := &choices{data}
	dt := structureTypes[c.intn(len(structureTypes))]
	isMasked := c.oneIn(4)
	dims := 1 + c.intn(3)
	shape := c.shape(dims)
	axis := c.intn(dims)
	ms := []model{c.model(dt, shape, edgeValues(dt), isMasked)}
	op := []string{"Concat", "Stack", "Repeat", "ByIndices", "Copy"}[c.intn(5)]
	if op == "Concat" || op == "Stack" {
		for n := c.intn(4); n > 0; n-- {
			s := shape.Clone()
			if op == "Concat" {
				s[axis] = 1 + c.intn(3)
			}
			ms = append(ms, c.model(dt, s, edgeValues(dt), isMasked && c.bool()))
		}
	}
	operands := make([]*placed, len(ms))
	for i, m := range ms {
		operands[i] = c.place(t, m)
	}
	var others []Tensor
	for _, p := range operands[1:] {
		others = append(others, p.Dense)
	}

	var want model
	var dest *placed
	args := ""
	var got Tensor
	var err, panicked error
	first := operands[0].Dense
	switch op {
	case "Concat":
		want = joined(axis, false, ms)
		if len(want.vals) == 0 && isKnown("Concat of empty tensors") {
			return
		}
		got, err, panicked = catchPanic(func() (Tensor, error) { return Concat(axis, first, others...) })
	case "Stack":
		if len(ms) == 1 && isKnown("Stack of a single tensor") {
			return
		}
		axis = c.intn(dims + 1)
		want = joined(axis, true, ms)
		got, err, panicked = catchPanic(func() (Tensor, error) { return Stack(axis, first, others...) })
	case "Repeat":
		n := 1 + c.intn(3)
		args = fmt.Sprintf(" %d times", n)
		want = ms[0].repeat(axis, n)
		got, err, panicked = catchPanic(func() (Tensor, error) { return Repeat(first, axis, n) })
	case "ByIndices":
		if isMasked || shape[axis] == 0 {
			return // masked tensors are rejected
		}
		indices := make([]int, 1+c.intn(5))
		for i := range indices {
			indices[i] = c.intn(shape[axis])
		}
		args = fmt.Sprintf(" %v", indices)
		s := shape.Clone()
		s[axis] = len(indices)
		want = ms[0].pick(s, func(coords []int) []int {
			from := append([]int{}, coords...)
			from[axis] = indices[from[axis]]
			return from
		})
		got, err, panicked = catchPanic(func() (Tensor, error) { return ByIndices(first, New(WithBacking(indices)), axis) })
	case "Copy":
		want = ms[0]
		dest = c.place(t, c.model(dt, shape, edgeValues(dt), isMasked))
		got, err, panicked = catchPanic(func() (Tensor, error) { return dest.Dense, Copy(dest.Dense, first) })
	}
	describe := func() string {
		s := fmt.Sprintf("%v%v, axis %d", op, args, axis)
		for i, m := range ms {
			s += fmt.Sprintf("\noperand %d: %v (%v)", i, m, operands[i].layout)
		}
		if dest != nil {
			s += "\ndestination: " + dest.layout
		}
		return s
	}
	if panicked != nil {
		err = panicked
	}
	if err == nil {
		err = compare(got, want, 0)
	}
	if err == nil && dest != nil {
		err = dest.changes(true)
	}
	for i, p := range operands {
		if e := p.changes(false); e != nil && err == nil {
			err = fmt.Errorf("operand %d: %v", i, e)
		}
	}
	if err != nil {
		t.Fatalf("%v\n%v", err, describe())
	}
}
