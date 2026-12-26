package tensor

import (
	"bytes"
	"fmt"
	"math"
	"strings"
	"testing"
)

// checkMasks compares the methods that count, find and fill masked elements with loops over a model. It also checks Apply,
// Norm, Trace, Diag, and reading CSV files, for tensors with or without masks.
func checkMasks(t testing.TB, data []byte) {
	c := &choices{data}
	op := []string{"MaskedCount", "NonMaskedCount", "MaskedAny", "MaskedAll", "Filled", "FlatMasked", "FlatNotMasked", "ByValue",
		"Apply", "Norm", "Trace", "Diag", "ReadCSV"}[c.intn(13)]
	dt := []Dtype{Float64, Float32, Int, Uint8}[c.intn(4)]
	if op == "Norm" || op == "Apply" {
		dt = propertyFloats[c.intn(2)]
	}
	dims := 1 + c.intn(3)
	masked := c.bool()
	switch op {
	case "Trace":
		dims, masked = 2, false
	case "Diag":
		dims, masked = 1+c.intn(2), false
	case "ReadCSV":
		dims, masked = 2, false
	case "Norm":
		masked = false
	}
	shape := c.shape(dims)
	m := c.model(dt, shape, smallValues(dt), masked)
	p := c.place(t, m)
	T := p.Dense

	desc := op
	var err, panicked error
	switch op {
	case "MaskedCount", "NonMaskedCount", "MaskedAny", "MaskedAll":
		var along []int
		if c.bool() {
			along = []int{c.intn(dims)}
			desc = fmt.Sprintf("%s along %v", op, along)
		}
		var got interface{}
		_, err, panicked = catchPanic(func() (Tensor, error) {
			switch op {
			case "MaskedCount":
				got = T.MaskedCount(along...)
			case "NonMaskedCount":
				got = T.NonMaskedCount(along...)
			case "MaskedAny":
				got = T.MaskedAny(along...)
			default:
				got = T.MaskedAll(along...)
			}
			return nil, nil
		})
		if panicked != nil {
			break
		}
		// count the elements with an optional axis
		s := Shape{}
		if along != nil {
			s = append(append(s, shape[:along[0]]...), shape[along[0]+1:]...)
		}
		counts, sizes := make([]int, s.TotalSize()), make([]int, s.TotalSize())
		for i := range m.vals {
			at := 0
			if along != nil {
				coords := coordsOf(shape, i)
				at = indexOf(s, append(append([]int{}, coords[:along[0]]...), coords[along[0]+1:]...))
			}
			sizes[at]++
			if m.isMasked(i) {
				counts[at]++
			}
		}
		want := model{dt: Int, shape: s, vals: make([]interface{}, len(counts))}
		if strings.HasPrefix(op, "MaskedA") {
			want.dt = Bool
		}
		for i, n := range counts {
			switch op {
			case "MaskedCount":
				want.vals[i] = n
			case "NonMaskedCount":
				want.vals[i] = sizes[i] - n
			case "MaskedAny":
				want.vals[i] = n > 0
			default:
				want.vals[i] = m.mask != nil && n == sizes[i]
			}
		}
		result, ok := got.(*Dense)
		if !ok {
			result = New(FromScalar(got))
		}
		err = compare(result, want, 0)
	case "Filled":
		var x interface{}
		x, err = T.Filled(ofFloat(dt, 7))
		if err != nil {
			break
		}
		want := model{dt: dt, shape: shape, vals: append([]interface{}{}, m.vals...), mask: nil}
		for i := range want.vals {
			if m.isMasked(i) {
				want.vals[i] = ofFloat(dt, 7)
			}
		}
		if got := elementsOf(x.(*Dense)); fmt.Sprint(got) != fmt.Sprint(want.vals) {
			err = fmt.Errorf("got %v, want %v", got, want.vals)
		}
	case "FlatMasked", "FlatNotMasked":
		var got []Slice
		var first, last int
		if op == "FlatMasked" {
			got = T.FlatMaskedContiguous()
			first, last = T.FlatMaskedEdges()
		} else {
			got = T.FlatNotMaskedContiguous()
			first, last = T.FlatNotMaskedEdges()
		}
		marks := make([]bool, len(m.vals))
		for _, s := range got {
			for i := s.Start(); i < s.End(); i++ {
				marks[i] = true
			}
		}
		wantFirst, wantLast := -1, -1
		for i := range marks {
			want := m.isMasked(i) == (op == "FlatMasked")
			if marks[i] != want {
				err = fmt.Errorf("element %d is in the ranges %v: %v", i, got, marks[i])
			}
			if want {
				if wantFirst < 0 {
					wantFirst = i
				}
				wantLast = i
			}
		}
		if err == nil && (first != wantFirst || last != wantLast) {
			err = fmt.Errorf("the edges are %d and %d instead of %d and %d", first, last, wantFirst, wantLast)
		}
	case "ByValue":
		x := toFloat(smallValues(dt)[c.intn(6)])
		kind := c.intn(4)
		desc = fmt.Sprintf("ByValue %d with %v", kind, x)
		v := ofFloat(dt, x)
		_, err, panicked = catchPanic(func() (Tensor, error) {
			switch kind {
			case 0:
				return nil, T.MaskedEqual(v)
			case 1:
				return nil, T.MaskedGreater(v)
			case 2:
				return nil, T.MaskedLessEqual(v)
			}
			return nil, T.MaskedInside(v, ofFloat(dt, x+1))
		})
		if err != nil || panicked != nil {
			break
		}
		want := m
		want.mask = make([]bool, len(m.vals))
		for i, e := range m.vals {
			e := toFloat(e)
			want.mask[i] = m.isMasked(i) || [...]bool{e == x, e > x, e <= x, e >= x && e <= x+1}[kind]
		}
		err = compare(T, want, 0)
		if err == nil {
			err = p.changes(true)
		}
		p = nil
	case "Apply":
		var opts []FuncOpt
		if c.bool() {
			opts = append(opts, UseUnsafe())
			desc += " unsafe"
		}
		want := m
		want.vals = make([]interface{}, len(m.vals))
		for i, x := range m.vals {
			want.vals[i] = ofFloat(dt, toFloat(x)*2+1)
		}
		var got Tensor
		got, err, panicked = catchPanic(func() (Tensor, error) {
			if dt == Float32 {
				return T.Apply(func(x float32) float32 { return x*2 + 1 }, opts...)
			}
			return T.Apply(func(x float64) float64 { return x*2 + 1 }, opts...)
		})
		if err == nil && panicked == nil {
			err = compare(got, want, 0)
			if err == nil && opts != nil {
				err = p.changes(true)
				p = nil
			}
		}
	case "Norm":
		ord := []NormOrder{UnorderedNorm(), Norm(1), Norm(2), InfNorm(), NegInfNorm(), Norm(3), FrobeniusNorm(), NuclearNorm()}[c.intn(8)]
		axis := c.intn(dims)
		desc = fmt.Sprintf("Norm %v along %d", ord, axis)
		s := append(append(Shape{}, shape[:axis]...), shape[axis+1:]...)
		want := model{dt: dt, shape: s, vals: make([]interface{}, s.TotalSize())}
		for i := range want.vals {
			coords := coordsOf(s, i)
			sum, largest, smallest := 0.0, 0.0, math.Inf(1)
			pow := 2.0
			if !ord.IsUnordered() && !ord.IsFrobenius() && !ord.IsInf(0) {
				pow = float64(ord)
			}
			for k := 0; k < shape[axis]; k++ {
				from := append(append(append([]int{}, coords[:axis]...), k), coords[axis:]...)
				x := math.Abs(toFloat(m.vals[indexOf(shape, from)]))
				sum += math.Pow(x, pow)
				largest, smallest = math.Max(largest, x), math.Min(smallest, x)
			}
			switch {
			case ord.IsInf(1):
				sum = largest
			case ord.IsInf(-1):
				sum = smallest
			default:
				sum = math.Pow(sum, 1/pow)
			}
			want.vals[i] = ofFloat(dt, sum)
		}
		var got Tensor
		got, err, panicked = catchPanic(func() (Tensor, error) { return T.Norm(ord, axis) })
		switch wantErr := ord.IsNuclear() || ord.IsInf(0) && shape[axis] == 0; {
		case panicked != nil:
		case wantErr && err != nil:
			err = nil // the nuclear norm of vectors, or the maximum of nothing
		case wantErr:
			err = fmt.Errorf("expected an error, got %v", got)
		case err == nil:
			err = compare(got, want, 1e-5)
		}
	case "Trace":
		want := 0.0
		for i := 0; i < MinInt(shape[0], shape[1]); i++ {
			want += toFloat(m.vals[i*shape[1]+i])
		}
		var x interface{}
		_, err, panicked = catchPanic(func() (_ Tensor, err error) { x, err = T.Trace(); return nil, err })
		if err == nil && panicked == nil && x != ofFloat(dt, want) {
			err = fmt.Errorf("got %v, want %v", x, want)
		}
	case "Diag":
		want := model{dt: dt}
		if dims == 1 {
			want.shape = Shape{shape[0], shape[0]}
			want.vals = make([]interface{}, shape[0]*shape[0])
			for i := range want.vals {
				want.vals[i] = ofFloat(dt, 0)
				if i%(shape[0]+1) == 0 {
					want.vals[i] = m.vals[i/(shape[0]+1)]
				}
			}
		} else {
			want.shape = Shape{MinInt(shape[0], shape[1])}
			for i := 0; i < want.shape[0]; i++ {
				want.vals = append(want.vals, m.vals[i*shape[1]+i])
			}
		}
		var got Tensor
		got, err, panicked = catchPanic(func() (Tensor, error) { return Diag(T) })
		if err == nil && panicked == nil {
			err = compare(got, want, 0)
		}
	case "ReadCSV":
		if shape.TotalSize() == 0 {
			// these files are empty, or have empty lines
			_, err, panicked = catchPanic(func() (Tensor, error) {
				got := new(Dense)
				if err := got.ReadCSV(strings.NewReader(strings.Repeat("\n", shape[0])), As(dt)); err == nil && got.Size() > 0 {
					return nil, fmt.Errorf("got %v from an empty file", got)
				}
				return nil, nil
			})
			break
		}
		var buf bytes.Buffer
		for i, x := range m.vals {
			fmt.Fprint(&buf, x)
			if (i+1)%shape[1] == 0 {
				buf.WriteByte('\n')
			} else {
				buf.WriteByte(',')
			}
		}
		got := new(Dense)
		_, err, panicked = catchPanic(func() (Tensor, error) { return nil, got.ReadCSV(&buf, As(dt)) })
		if err == nil && panicked == nil {
			err = compare(got, m, 0)
		}
	}
	if panicked != nil {
		err = panicked
	}
	if err == nil && p != nil {
		err = p.changes(false)
	}
	if err != nil {
		t.Fatalf("%v\n%v\ntensor: %v (%v)", err, desc, m, p.describe())
	}
}

func (p *placed) describe() string {
	if p == nil {
		return "changed in place"
	}
	return p.layout
}
