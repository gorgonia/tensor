package tensor

import (
	"bytes"
	"fmt"
	"math"
	"testing"
)

// The elements are small integers here, so that the results are exact and do not depend on the order of the additions.

func toFloat(x interface{}) float64 {
	switch v := x.(type) {
	case float64:
		return v
	case float32:
		return float64(v)
	case int:
		return float64(v)
	case int8:
		return float64(v)
	case int32:
		return float64(v)
	case int64:
		return float64(v)
	case uint8:
		return float64(v)
	case uint64:
		return float64(v)
	}
	panic(fmt.Sprintf("%T is not a number", x))
}

func ofFloat(dt Dtype, x float64) interface{} {
	switch dt {
	case Float64:
		return x
	case Float32:
		return float32(x)
	case Int:
		return int(x)
	case Int8:
		return int8(int64(x))
	case Int32:
		return int32(int64(x))
	case Int64:
		return int64(x)
	case Uint8:
		return uint8(int64(x))
	case Uint64:
		return uint64(int64(x))
	}
	panic(fmt.Sprintf("%v is not a number", dt))
}

// matMul multiplies the last axis of a and the first axis of b, so it also works for vectors.
func (m model) matMul(b model) model {
	inner := b.shape[0]
	shape := append(m.shape[:len(m.shape)-1:len(m.shape)-1], b.shape[1:]...)
	r := model{dt: m.dt, shape: shape, vals: make([]interface{}, shape.TotalSize())}
	cols := b.shape[1:].TotalSize()
	for i := range r.vals {
		sum := 0.0
		for k := 0; k < inner; k++ {
			sum += toFloat(m.vals[i/cols*inner+k]) * toFloat(b.vals[k*cols+i%cols])
		}
		r.vals[i] = ofFloat(m.dt, sum)
	}
	return r
}

// checkProducts compares products of matrices and vectors with the definition, and with each other.
func checkProducts(t testing.TB, data []byte) {
	c := &choices{data}
	dt := propertyFloats[c.intn(2)]
	vals := smallValues(dt)
	n, k, l := c.shape(1)[0], c.shape(1)[0], c.shape(1)[0]
	op := []string{"MatMul", "MatVecMul", "Inner", "Outer", "TensorMul", "Dot", "transposed", "associative"}[c.intn(8)]
	var a, b model
	switch op {
	case "MatVecMul":
		a, b = c.model(dt, Shape{n, k}, vals, false), c.model(dt, Shape{k}, vals, false)
	case "Inner":
		a, b = c.model(dt, Shape{k}, vals, false), c.model(dt, Shape{k}, vals, false)
	case "Outer":
		a, b = c.model(dt, Shape{n}, vals, false), c.model(dt, Shape{l}, vals, false)
	case "TensorMul":
		a, b = c.model(dt, Shape{n, 2, k}, vals, false), c.model(dt, Shape{k, l, 3}, vals, false)
	default:
		a, b = c.model(dt, Shape{n, k}, vals, false), c.model(dt, Shape{k, l}, vals, false)
	}
	if op == "Dot" && (n < 2 || k < 2 || l < 2) {
		return // matrices with a single row or column are vectors for Dot
	}
	A, B := c.place(t, a), c.place(t, b)
	if op == "TensorMul" && (A.DataOrder().IsColMajor() || B.DataOrder().IsColMajor()) && isKnown("TensorMul with different data orders") {
		return
	}
	var opts []FuncOpt
	var dest *placed
	var want model
	var got Tensor
	var err, panicked error
	if op == "Outer" {
		want = a.reshape(Shape{n, 1}).matMul(b.reshape(Shape{1, l}))
	} else {
		want = a.matMul(b)
	}
	old := model{}
	if kind := c.intn(3); kind > 0 && (op == "MatMul" || op == "MatVecMul" || op == "Outer") {
		old = c.model(dt, want.shape, vals, false)
		dest = c.place(t, old)
		if kind == 1 {
			opts = append(opts, WithReuse(dest.Dense))
		} else {
			opts = append(opts, WithIncr(dest.Dense))
			for i := range want.vals {
				want.vals[i], _ = reference("Add", want.vals[i], old.vals[i])
			}
		}
	}
	got, err, panicked = catchPanic(func() (Tensor, error) {
		switch op {
		case "MatMul":
			return MatMul(A.Dense, B.Dense, opts...)
		case "MatVecMul":
			return MatVecMul(A.Dense, B.Dense, opts...)
		case "Outer":
			return Outer(A.Dense, B.Dense, opts...)
		case "TensorMul":
			return A.Dense.TensorMul(B.Dense, []int{2}, []int{0})
		case "Dot":
			return Dot(A.Dense, B.Dense)
		case "Inner":
			x, err := Inner(A.Dense, B.Dense)
			if err != nil {
				return nil, err
			}
			return New(FromScalar(x)), nil
		case "transposed": // a·b = (bᵀ·aᵀ)ᵀ
			at, err := A.Dense.SafeT(1, 0)
			if err != nil {
				return nil, err
			}
			bt, err := B.Dense.SafeT(1, 0)
			if err != nil {
				return nil, err
			}
			r, err := MatMul(bt, at)
			if err != nil {
				return nil, err
			}
			return r, r.(*Dense).T(1, 0)
		case "associative": // a·(b·1) = (a·b)·1
			ones := New(WithShape(l), Of(dt))
			if err := ones.Memset(ofFloat(dt, 1)); err != nil {
				return nil, err
			}
			want = want.matMul(model{dt: dt, shape: Shape{l}, vals: elementsOf(ones)})
			r, err := MatVecMul(B.Dense, ones)
			if err != nil {
				return nil, err
			}
			return MatVecMul(A.Dense, r)
		}
		panic(op)
	})
	if panicked != nil {
		err = panicked
	}
	if err == nil {
		err = compare(got, want, 0)
	}
	for i, p := range []*placed{A, B} {
		if e := p.changes(false); e != nil && err == nil {
			err = fmt.Errorf("operand %d: %v", i, e)
		}
	}
	if err == nil && dest != nil {
		err = dest.changes(true)
	}
	if err != nil {
		s := ""
		if dest != nil {
			s = fmt.Sprintf("\ndestination: %v (%v), %d options", old, dest.layout, len(opts))
		}
		t.Fatalf("%v\n%v, result\noperand 0: %v (%v)\noperand 1: %v (%v)%v", err, op, a, A.layout, b, B.layout, s)
	}
}

// reduce calculates the reductions along some axes. Masked elements are left out, and the result is masked if there are no
// other elements.
func (m model) reduce(op string, along []int) model {
	isReduced := make([]bool, len(m.shape))
	for _, axis := range along {
		isReduced[axis] = true
	}
	if len(along) == 0 {
		for i := range isReduced {
			isReduced[i] = true
		}
	}
	shape := Shape{}
	for d, n := range m.shape {
		if !isReduced[d] {
			shape = append(shape, n)
		}
	}
	r := model{dt: m.dt, shape: shape, vals: make([]interface{}, shape.TotalSize())}
	sums, isSet := make([]float64, len(r.vals)), make([]bool, len(r.vals))
	for i, x := range m.vals {
		if m.isMasked(i) {
			continue
		}
		var to []int
		for d, k := range coordsOf(m.shape, i) {
			if !isReduced[d] {
				to = append(to, k)
			}
		}
		j, v := indexOf(shape, to), toFloat(x)
		switch {
		case !isSet[j]:
			sums[j] = v
		case op == "Sum":
			sums[j] += v
		case op == "Max":
			sums[j] = math.Max(sums[j], v)
		case op == "Min":
			sums[j] = math.Min(sums[j], v)
		}
		isSet[j] = true
	}
	if m.mask != nil {
		r.mask = make([]bool, len(r.vals))
	}
	for j := range r.vals {
		r.vals[j] = ofFloat(m.dt, sums[j])
		if r.mask != nil {
			r.mask[j] = !isSet[j] && len(m.vals) > 0
		}
	}
	return r
}

func checkReductions(t testing.TB, data []byte) {
	c := &choices{data}
	op := []string{"Sum", "Max", "Min", "Argmax", "Argmin", "SoftMax", "LogSoftMax"}[c.intn(7)]
	dt := propertyNumbers[c.intn(len(propertyNumbers))]
	if op == "SoftMax" || op == "LogSoftMax" {
		dt = propertyFloats[c.intn(2)]
	}
	dims := 1 + c.intn(4)
	shape := c.shape(dims)
	if shape.TotalSize() == 0 && op != "Sum" {
		return // these are errors or empty, and empty_tensors_test.go checks them
	}
	isMasked := c.oneIn(4) && (op == "Sum" || op == "Max" || op == "Min")
	values := smallValues(dt)
	if (dt == Float64 || dt == Float32) && (op == "Max" || op == "Min") && c.bool() {
		values = edgeValues(dt)
	}
	m := c.model(dt, shape, values, isMasked)
	for _, x := range m.vals {
		if x != x && isKnown("NaN in Max and Min") {
			return
		}
	}
	p := c.place(t, m)
	T := p.Dense
	var want model
	var got Tensor
	var err, panicked error
	var along []int
	tolerance := 0.0
	switch op {
	case "Sum", "Max", "Min":
		along = c.perm(dims)[:c.intn(dims+1)]
		want = m.reduce(op, along)
		got, err, panicked = catchPanic(func() (Tensor, error) {
			switch op {
			case "Sum":
				return T.Sum(append([]int{}, along...)...)
			case "Max":
				return T.Max(append([]int{}, along...)...)
			}
			return T.Min(append([]int{}, along...)...)
		})
	case "Argmax", "Argmin":
		axis := c.intn(dims)
		along = []int{axis}
		s := append(append(Shape{}, shape[:axis]...), shape[axis+1:]...)
		want = model{dt: Int, shape: s, vals: make([]interface{}, s.TotalSize())}
		for i := range want.vals {
			coords := coordsOf(s, i)
			best := 0
			at := func(k int) float64 {
				from := append(append(append([]int{}, coords[:axis]...), k), coords[axis:]...)
				return toFloat(m.vals[indexOf(shape, from)])
			}
			for k := 1; k < shape[axis]; k++ {
				if op == "Argmax" && at(k) > at(best) || op == "Argmin" && at(k) < at(best) {
					best = k
				}
			}
			want.vals[i] = best
		}
		got, err, panicked = catchPanic(func() (Tensor, error) {
			if op == "Argmax" {
				return Argmax(T, axis)
			}
			return Argmin(T, axis)
		})
	default:
		axis := c.intn(dims)
		along = []int{axis}
		tolerance = 1e-5
		exp := m
		exp.vals = make([]interface{}, len(m.vals))
		for i, x := range m.vals {
			exp.vals[i] = ofFloat(dt, math.Exp(toFloat(x)))
		}
		sums := exp.reduce("Sum", along)
		want = m
		want.vals = make([]interface{}, len(m.vals))
		for i, x := range m.vals {
			coords := coordsOf(shape, i)
			sum := toFloat(sums.vals[indexOf(sums.shape, append(append([]int{}, coords[:axis]...), coords[axis+1:]...))])
			if op == "SoftMax" {
				want.vals[i] = ofFloat(dt, math.Exp(toFloat(x))/sum)
			} else {
				want.vals[i] = ofFloat(dt, toFloat(x)-math.Log(sum))
			}
		}
		got, err, panicked = catchPanic(func() (Tensor, error) {
			if op == "SoftMax" {
				return SoftMax(T, axis)
			}
			return LogSoftMax(T, axis)
		})
		if err == nil && panicked == nil && op == "LogSoftMax" {
			// they are close to zero for the largest element, so the difference is not relative
			for i, x := range elementsOf(got.(*Dense)) {
				if math.Abs(toFloat(x)-toFloat(want.vals[i])) < tolerance {
					want.vals[i] = x
				}
			}
		}
	}
	if panicked != nil {
		err = panicked
	}
	if err == nil {
		err = compare(got, want, tolerance)
	}
	if err == nil {
		err = p.changes(false)
	}
	if err != nil {
		t.Fatalf("%v\n%v, result\nalong %v\noperand 0: %v (%v)", err, op, along, m, p.layout)
	}
}

// checkFormats writes a tensor in every format and reads it.
func checkFormats(t testing.TB, data []byte) {
	c := &choices{data}
	formats := []string{"gob", "npy", "FlatBuffers", "protobuf"}
	format := formats[c.intn(len(formats))]
	types := []Dtype{Float64, Float32, Int8, Int32, Int64, Uint8, Uint64, Complex128, Bool, String}
	if format == "npy" {
		types = []Dtype{Float64, Float32, Int8, Uint8, Complex128} // the other integers can be read as int
	}
	dt := types[c.intn(len(types))]
	isMasked := format != "npy" && c.oneIn(4) // npy files do not have masks
	if (format == "FlatBuffers" || format == "protobuf") && isKnown("masks in FlatBuffers and protobuf") {
		isMasked = false
	}
	m := c.model(dt, c.shape(c.intn(4)), edgeValues(dt), isMasked)
	if format == "gob" && m.shape.IsScalar() && isKnown("scalars in gob") {
		return
	}
	p := c.place(t, m)
	T, got := p.Dense, new(Dense)
	_, err, panicked := catchPanic(func() (Tensor, error) {
		switch format {
		case "gob":
			buf, err := T.GobEncode()
			if err != nil {
				return nil, err
			}
			return nil, got.GobDecode(buf)
		case "npy":
			var buf bytes.Buffer
			if err := T.WriteNpy(&buf); err != nil {
				return nil, err
			}
			return nil, got.ReadNpy(&buf)
		case "FlatBuffers":
			buf, err := T.FBEncode()
			if err != nil {
				return nil, err
			}
			return nil, got.FBDecode(buf)
		}
		buf, err := T.PBEncode()
		if err != nil {
			return nil, err
		}
		return nil, got.PBDecode(buf)
	})
	if panicked != nil {
		err = panicked
	}
	if err == nil {
		err = compare(got, m, 0)
	}
	if err == nil {
		err = p.changes(false)
	}
	if err != nil {
		t.Fatalf("%v\n%v, result\noperand 0: %v (%v)", err, format, m, p.layout)
	}
}

// checkInvalid calls operations with arguments that can be invalid. They can fail, but they must not panic or change the
// operands.
func checkInvalid(t testing.TB, data []byte) {
	c := &choices{data}
	types := []Dtype{Float64, Int, Bool, String, Float32}
	a := c.model(types[c.intn(len(types))], c.shape(c.intn(4)), edgeValues(types[0]), false)
	a.dt = types[c.intn(len(types))]
	for i := range a.vals {
		a.vals[i] = edgeValues(a.dt)[c.intn(len(edgeValues(a.dt)))]
	}
	b := model{dt: types[c.intn(len(types))], shape: c.shape(c.intn(4))}
	b.vals = make([]interface{}, b.shape.TotalSize())
	for i := range b.vals {
		b.vals[i] = edgeValues(b.dt)[c.intn(len(edgeValues(b.dt)))]
	}
	A, B := c.place(t, a), c.place(t, b)
	axis, other := c.intn(8)-3, c.intn(8)-3
	x, y := A.Dense, B.Dense
	ops := []struct {
		name string
		f    func() (Tensor, error)
	}{
		{"Add", func() (Tensor, error) { return Add(x, y) }},
		{"Div", func() (Tensor, error) { return Div(x, y) }},
		{"Gt", func() (Tensor, error) { return Gt(x, y) }},
		{"ElEq", func() (Tensor, error) { return ElEq(x, y) }},
		{"MaxBetween", func() (Tensor, error) { return MaxBetween(x, y) }},
		{"Neg", func() (Tensor, error) { return Neg(x) }},
		{"Exp", func() (Tensor, error) { return Exp(x) }},
		{"MatMul", func() (Tensor, error) { return MatMul(x, y) }},
		{"MatVecMul", func() (Tensor, error) { return MatVecMul(x, y) }},
		{"Outer", func() (Tensor, error) { return Outer(x, y) }},
		{"Inner", func() (Tensor, error) { _, err := Inner(x, y); return nil, err }},
		{"Dot", func() (Tensor, error) { return Dot(x, y) }},
		{"TensorMul", func() (Tensor, error) { return x.TensorMul(y, []int{axis}, []int{other}) }},
		{"Concat", func() (Tensor, error) { return Concat(axis, x, y) }},
		{"Stack", func() (Tensor, error) { return Stack(axis, x, y) }},
		{"Repeat", func() (Tensor, error) { return Repeat(x, axis, other) }},
		{"Sum", func() (Tensor, error) { return x.Sum(axis) }},
		{"Max", func() (Tensor, error) { return x.Max(axis, other) }},
		{"Argmax", func() (Tensor, error) { return Argmax(x, axis) }},
		{"SoftMax", func() (Tensor, error) { return SoftMax(x, axis) }},
		{"Transpose", func() (Tensor, error) { return Transpose(x, axis, other) }},
		{"SafeT", func() (Tensor, error) { return x.SafeT(axis, other) }},
		{"RollAxis", func() (Tensor, error) { return x.RollAxis(axis, other, true) }},
		{"Slice", func() (Tensor, error) { return x.Slice(makeRS(axis, other)) }},
		{"Narrow", func() (Tensor, error) { return x.Narrow(axis, other, 1) }},
		{"At", func() (Tensor, error) { _, err := x.At(axis, other); return nil, err }},
		{"Reshape", func() (Tensor, error) { r := x.Clone().(*Dense); return r, r.Reshape(axis, other) }},
		{"ByIndices", func() (Tensor, error) { return ByIndices(x, New(WithBacking([]int{0, other})), axis) }},
		{"Diag", func() (Tensor, error) { return Diag(x) }},
		{"Trace", func() (Tensor, error) { _, err := x.Trace(); return nil, err }},
		{"Norm", func() (Tensor, error) { return x.Norm(Norm(2), axis) }},
		{"Add reuse", func() (Tensor, error) { return Add(x, x, WithReuse(y)) }},
		{"Gt reuse", func() (Tensor, error) { return Gt(x, x, WithReuse(y)) }},
		{"Clamp", func() (Tensor, error) { return Clamp(x, 0.0, 1.0) }},
		{"FMA", func() (Tensor, error) { return FMA(x, y, y) }},
		{"Copy", func() (Tensor, error) { return nil, Copy(y, x) }},
		{"SVD", func() (Tensor, error) {
			for _, v := range a.vals {
				if f, ok := v.(float64); ok && f-f != 0 && isKnown("SVD of infinities and NaN") {
					return nil, nil
				}
				if f, ok := v.(float32); ok && f-f != 0 && isKnown("SVD of infinities and NaN") {
					return nil, nil
				}
			}
			_, _, _, err := x.SVD(true, true)
			return nil, err
		}},
	}
	op := ops[c.intn(len(ops))]
	if isKnown("invalid arguments of " + op.name) {
		return
	}
	_, err, panicked := catchPanic(op.f)
	if panicked == nil {
		writesToB := map[string]bool{"Copy": true, "FMA": true, "Add reuse": true, "Gt reuse": true}[op.name]
		if panicked = A.changes(false); panicked == nil && (err != nil || !writesToB) {
			panicked = B.changes(false)
		}
	}
	if panicked != nil {
		t.Fatalf("%v (error: %v)\n%v, result\naxes %d and %d\noperand 0: %v (%v)\noperand 1: %v (%v)", panicked, err, op.name, axis, other, a, A.layout, b, B.layout)
	}
}
