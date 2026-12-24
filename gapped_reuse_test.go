package tensor

import (
	"fmt"
	"math"
	"reflect"
	"testing"
)

func TestReuse_viewsWithGaps(t *testing.T) {
	shape := Shape{3, 4}
	at := func(T Tensor, r, c int) float64 {
		x, err := T.At(r, c)
		if err != nil {
			t.Fatal(err)
		}
		switch x := x.(type) {
		case float64:
			return x
		case float32:
			return float64(x)
		case bool:
			if x {
				return 1
			}
			return 0
		}
		panic("unexpected type")
	}
	fill := func(T *Dense, f func(i int) float64) *Dense {
		s := T.Shape()
		for i := 0; i < s.TotalSize(); i++ {
			var x interface{} = f(i)
			switch T.Dtype() {
			case Float32:
				x = float32(f(i))
			case Bool:
				x = f(i) != 0
			}
			if err := T.SetAt(x, i/s[1], i%s[1]); err != nil {
				t.Fatal(err)
			}
		}
		return T
	}
	// view returns a tensor and the slice of it that the results are written to
	views := map[string]func(dt Dtype, e Engine) (parent, view *Dense){
		"row major": func(dt Dtype, e Engine) (*Dense, *Dense) {
			parent := fill(New(WithShape(5, 6), Of(dt), WithEngine(e)), func(int) float64 { return 100 })
			view, _ := parent.Slice(makeRS(1, 4), makeRS(1, 5))
			return parent, view.(*Dense)
		},
		"col major": func(dt Dtype, e Engine) (*Dense, *Dense) {
			parent := fill(New(WithShape(5, 6), Of(dt), AsFortran(nil), WithEngine(e)), func(int) float64 { return 100 })
			view, _ := parent.Slice(makeRS(1, 4), makeRS(1, 5))
			return parent, view.(*Dense)
		},
		"steps": func(dt Dtype, e Engine) (*Dense, *Dense) {
			parent := fill(New(WithShape(6, 8), Of(dt), WithEngine(e)), func(int) float64 { return 100 })
			view, _ := parent.Slice(makeRS(1, 6, 2), makeRS(0, 7, 2))
			return parent, view.(*Dense)
		},
		"transposed": func(dt Dtype, e Engine) (*Dense, *Dense) {
			parent := fill(New(WithShape(5, 6), Of(dt), WithEngine(e)), func(int) float64 { return 100 })
			view, _ := parent.Slice(makeRS(1, 5), makeRS(1, 4))
			if err := view.(*Dense).T(); err != nil {
				t.Fatal(err)
			}
			return parent, view.(*Dense)
		},
	}
	type operands struct{ a, b *Dense }
	ops := map[string]func(o operands, opts ...FuncOpt) (Tensor, error){
		"Add":        func(o operands, opts ...FuncOpt) (Tensor, error) { return Add(o.a, o.b, opts...) },
		"Sub scalar": func(o operands, opts ...FuncOpt) (Tensor, error) { return Sub(o.a, scalarOf(o.a, 2), opts...) },
		"scalar Sub": func(o operands, opts ...FuncOpt) (Tensor, error) { return Sub(scalarOf(o.a, 2), o.a, opts...) },
		"Neg":        func(o operands, opts ...FuncOpt) (Tensor, error) { return Neg(o.a, opts...) },
		"Square":     func(o operands, opts ...FuncOpt) (Tensor, error) { return Square(o.a, opts...) },
		"Clamp": func(o operands, opts ...FuncOpt) (Tensor, error) {
			return Clamp(o.a, scalarOf(o.a, 2), scalarOf(o.a, 7), opts...)
		},
		"MaxBetween":   func(o operands, opts ...FuncOpt) (Tensor, error) { return MaxBetween(o.a, o.b, opts...) },
		"Min scalar":   func(o operands, opts ...FuncOpt) (Tensor, error) { return MinBetween(o.a, scalarOf(o.a, 4), opts...) },
		"Gt same type": func(o operands, opts ...FuncOpt) (Tensor, error) { return Gt(o.a, o.b, append(opts, AsSameType())...) },
		"Gt scalar": func(o operands, opts ...FuncOpt) (Tensor, error) {
			return Gt(o.a, scalarOf(o.a, 4), append(opts, AsSameType())...)
		},
		"SoftMax":     func(o operands, opts ...FuncOpt) (Tensor, error) { return SoftMax(o.a, 1, opts...) },
		"SoftMaxB":    func(o operands, opts ...FuncOpt) (Tensor, error) { return SoftMaxB(o.a, o.b, 1, opts...) },
		"LogSoftMax":  func(o operands, opts ...FuncOpt) (Tensor, error) { return LogSoftMax(o.a, 0, opts...) },
		"LogSoftMaxB": func(o operands, opts ...FuncOpt) (Tensor, error) { return LogSoftMaxB(o.a, o.b, 0, opts...) },
		"ByIndices": func(o operands, opts ...FuncOpt) (Tensor, error) {
			return ByIndices(o.a, New(WithBacking([]int{2, 0, 2})), 0, opts...)
		},
		"Apply": func(o operands, opts ...FuncOpt) (Tensor, error) {
			if o.a.Dtype() == Float32 {
				return o.a.Apply(func(x float32) float32 { return x + 1 }, opts...)
			}
			return o.a.Apply(func(x float64) float64 { return x + 1 }, opts...)
		},
		"Reduce": func(o operands, opts ...FuncOpt) (Tensor, error) {
			// along the last axis of a tensor with the elements of a in the first position of that axis
			a3, err := Repeat(o.a, 0, 1)
			if err != nil {
				return nil, err
			}
			if err = a3.Reshape(3, 4, 1); err != nil {
				return nil, err
			}
			if o.a.Dtype() == Float32 {
				return StdEng{}.Reduce(func(x, y float32) float32 { return x + y }, a3, 2, float32(0), opts...)
			}
			return StdEng{}.Reduce(func(x, y float64) float64 { return x + y }, a3, 2, 0.0, opts...)
		},
	}
	layouts := map[string]func(dt Dtype, e Engine) *Dense{
		"row major": func(dt Dtype, e Engine) *Dense { return New(WithShape(shape...), Of(dt), WithEngine(e)) },
		"col major": func(dt Dtype, e Engine) *Dense {
			return New(WithShape(shape...), Of(dt), AsFortran(nil), WithEngine(e))
		},
		"view": func(dt Dtype, e Engine) *Dense {
			v, _ := New(WithShape(5, 6), Of(dt), WithEngine(e)).Slice(makeRS(0, 3), makeRS(2, 6))
			return v.(*Dense)
		},
	}
	engines := map[string]struct {
		e  Engine
		dt Dtype
	}{"StdEng": {StdEng{}, Float64}, "StdEng float32": {StdEng{}, Float32}, "Float64Engine": {Float64Engine{}, Float64}, "Float32Engine": {Float32Engine{}, Float32}}

	fa, fb := func(i int) float64 { return float64(i*7%11 + 1) }, func(i int) float64 { return float64(i*5%7 + 1) }
	for engine, e := range engines {
		for name, op := range ops {
			for layoutA, makeA := range layouts {
				for viewName, makeView := range views {
					for _, incr := range []bool{false, true} {
						if incr && name == "ByIndices" {
							continue // it does not support increment tensors
						}
						id := fmt.Sprintf("%v/%v/%v/%v/incr=%v", engine, name, layoutA, viewName, incr)
						o := operands{fill(makeA(e.dt, e.e), fa), fill(New(WithShape(shape...), Of(e.dt), WithEngine(e.e)), fb)}
						want, err := op(operands{fill(New(WithShape(shape...), Of(e.dt), WithEngine(e.e)), fa), o.b})
						if err != nil {
							t.Fatalf("%v: %v", id, err)
						}
						parent, view := makeView(e.dt, e.e)
						if !view.Shape().Eq(shape) || !hasGaps(view) {
							t.Fatalf("%v: unexpected view with shape %v", id, view.Shape())
						}
						opt := WithReuse(view)
						if incr {
							opt = WithIncr(view)
						}
						got, err := op(o, opt)
						if err != nil {
							t.Errorf("%v: %v", id, err)
							continue
						}
						if got != Tensor(view) {
							t.Errorf("%v: expected the tensor that was passed in", id)
						}
						for i := 0; i < shape.TotalSize(); i++ {
							w := at(want, i/4, i%4)
							if incr {
								w += 100
							}
							if x := at(view, i/4, i%4); math.Abs(x-w) > 1e-4 {
								t.Errorf("%v: want %v at (%d, %d), got %v", id, w, i/4, i%4, x)
								break
							}
						}

						// with the view filled with its old value again, the parent has to be as it was
						fill(view, func(int) float64 { return 100 })
						cols := parent.Shape()[1]
						for i := 0; i < parent.Shape().TotalSize(); i++ {
							if x := at(parent, i/cols, i%cols); x != 100 {
								t.Errorf("%v: the element of the parent at (%d, %d) changed to %v", id, i/cols, i%cols, x)
								break
							}
						}
					}
				}
			}
		}
	}
}

func scalarOf(t *Dense, x float64) interface{} {
	if t.Dtype() == Float32 {
		return float32(x)
	}
	return x
}

func TestReuse_viewsWithGaps_bool(t *testing.T) {
	a := New(WithShape(2, 2), WithBacking([]float64{1, 5, 3, 7}))
	parent := New(WithShape(3, 3), Of(Bool))
	view, err := parent.Slice(makeRS(0, 2), makeRS(1, 3))
	if err != nil {
		t.Fatal(err)
	}
	if _, err = Gt(a, 2.0, WithReuse(view)); err != nil {
		t.Fatal(err)
	}
	want := []bool{false, false, true, false, true, true, false, false, false}
	if got := parent.Data().([]bool); !reflect.DeepEqual(got, want) {
		t.Errorf("want %v, got %v", want, got)
	}
}

func TestReuse_viewsWithGaps_shape(t *testing.T) {
	for e, dt := range map[Engine]Dtype{StdEng{}: Float64, Float64Engine{}: Float64, Float32Engine{}: Float32} {
		parent := New(WithShape(3, 3), Of(dt), WithEngine(e))
		view, err := parent.Slice(makeRS(0, 2), makeRS(0, 2))
		if err != nil {
			t.Fatal(err)
		}
		// 5 elements is the size of the memory of the view, including the gap
		for _, shape := range []Shape{{4}, {5}, {4, 1}} {
			ones := New(WithShape(shape...), WithBacking(Range(dt, 1, 1+shape.TotalSize())), WithEngine(e))
			for name, opt := range map[string]FuncOpt{"reuse": WithReuse(view), "incr": WithIncr(view)} {
				if _, err := Add(ones, ones, opt); err == nil {
					t.Errorf("%T: expected an error for a result with shape %v and %v", e, shape, name)
				}
			}
		}
		if !view.Shape().Eq(Shape{2, 2}) || !reflect.DeepEqual(parent.Data(), New(WithShape(3, 3), Of(dt)).Data()) {
			t.Errorf("%T: the tensors changed: %v %v", e, view.Shape(), parent.Data())
		}
	}
}

// The operands can be the slice that the result is written to, or overlap it. They have to be read before they are
// overwritten.
func TestReuse_viewsWithGaps_overlap(t *testing.T) {
	ops := map[string]func(a, b Tensor, opts ...FuncOpt) (Tensor, error){
		"Sub":        func(a, b Tensor, opts ...FuncOpt) (Tensor, error) { return Sub(a, b, opts...) },
		"scalar Sub": func(a, b Tensor, opts ...FuncOpt) (Tensor, error) { return Sub(10.0, b, opts...) },
		"MaxBetween": func(a, b Tensor, opts ...FuncOpt) (Tensor, error) { return MaxBetween(a, b, opts...) },
		"Gt": func(a, b Tensor, opts ...FuncOpt) (Tensor, error) {
			return Gt(a, b, append(opts, AsSameType())...)
		},
		"Square":   func(a, b Tensor, opts ...FuncOpt) (Tensor, error) { return Square(b, opts...) },
		"SoftMax":  func(a, b Tensor, opts ...FuncOpt) (Tensor, error) { return SoftMax(b, 0, opts...) },
		"SoftMaxB": func(a, b Tensor, opts ...FuncOpt) (Tensor, error) { return SoftMaxB(a, b, 1, opts...) },
	}
	type slices [2]Slice
	dest := slices{makeRS(1, 4), makeRS(1, 5)}
	operands := map[string]slices{
		"the same slice":   dest,
		"one row before":   {makeRS(0, 3), makeRS(1, 5)},
		"one row after":    {makeRS(2, 5), makeRS(1, 5)},
		"one column after": {makeRS(1, 4), makeRS(2, 6)},
		"diagonal":         {makeRS(0, 3), makeRS(0, 4)},
	}
	for name, op := range ops {
		for nameA, slicesA := range operands {
			for nameB, slicesB := range operands {
				for _, colMajor := range []bool{false, true} {
					id := fmt.Sprintf("%v, a is %v, b is %v, col major=%v", name, nameA, nameB, colMajor)
					newParent := func() *Dense {
						opts := []ConsOpt{WithShape(5, 6), Of(Float64)}
						if colMajor {
							opts = append(opts, AsFortran(nil))
						}
						parent := New(opts...)
						for i := range parent.Float64s() {
							parent.Float64s()[i] = float64(i * 7 % 11)
						}
						return parent
					}
					slice := func(parent *Dense, s slices) Tensor {
						view, err := parent.Slice(s[:]...)
						if err != nil {
							t.Fatal(err)
						}
						return view
					}

					// the same operation with tensors that do not overlap, written to the slice of another tensor
					want := newParent()
					result, err := op(slice(newParent(), slicesA), slice(newParent(), slicesB))
					if err != nil {
						t.Fatalf("%v: %v", id, err)
					}
					for r := 0; r < 3; r++ {
						for c := 0; c < 4; c++ {
							x, err := result.At(r, c)
							if err != nil {
								t.Fatal(err)
							}
							if err = want.SetAt(x, r+1, c+1); err != nil {
								t.Fatal(err)
							}
						}
					}

					parent := newParent()
					if _, err = op(slice(parent, slicesA), slice(parent, slicesB), WithReuse(slice(parent, dest))); err != nil {
						t.Errorf("%v: %v", id, err)
						continue
					}
					for i, x := range parent.Float64s() {
						if math.Abs(x-want.Float64s()[i]) > 1e-12 {
							t.Errorf("%v: want\n%v\ngot\n%v", id, want, parent)
							break
						}
					}
				}
			}
		}
	}
}
