package tensor

import (
	"bytes"
	"encoding/gob"
	"errors"
	"fmt"
	"testing"
)

func TestSaveLoad_layouts(t *testing.T) {
	coordOf := func(shape Shape, i int) []int {
		coord := make([]int, len(shape))
		for axis := len(shape) - 1; axis >= 0; axis-- {
			coord[axis] = i % shape[axis]
			i /= shape[axis]
		}
		return coord
	}
	layouts := map[string]func(dt Dtype, shape Shape) *Dense{
		"row major": func(dt Dtype, shape Shape) *Dense { return New(WithShape(shape...), Of(dt)) },
		"col major": func(dt Dtype, shape Shape) *Dense { return New(WithShape(shape...), Of(dt), AsFortran(nil)) },
		"transposed": func(dt Dtype, shape Shape) *Dense {
			reversed := make(Shape, len(shape))
			for i, dim := range shape {
				reversed[len(shape)-1-i] = dim
			}
			T := New(WithShape(reversed...), Of(dt))
			if len(shape) > 1 {
				if err := T.T(); err != nil {
					t.Fatal(err)
				}
			}
			return T
		},
		"view": func(dt Dtype, shape Shape) *Dense {
			larger, slices := make(Shape, len(shape)), make([]Slice, len(shape))
			for i, dim := range shape {
				larger[i], slices[i] = 2*dim+1, makeRS(1, 1+2*dim, 2)
				if dim == 1 {
					larger[i], slices[i] = 1, nil // slicing would remove the axis
				}
			}
			view, err := New(WithShape(larger...), Of(dt)).Slice(slices...)
			if err != nil {
				t.Fatal(err)
			}
			return view.(*Dense)
		},
	}
	formats := []struct {
		name string
		mask string // what happens to masked elements: they are kept, filled or ignored
		do   func(a, b *Dense) error
	}{
		{"gob", "kept", func(a, b *Dense) error {
			var buf bytes.Buffer
			if err := gob.NewEncoder(&buf).Encode(a); err != nil {
				return err
			}
			return gob.NewDecoder(&buf).Decode(b)
		}},
		{"npy", "filled", func(a, b *Dense) error {
			var buf bytes.Buffer
			if err := a.WriteNpy(&buf); err != nil {
				return err
			}
			return b.ReadNpy(&buf)
		}},
		{"csv", "filled", func(a, b *Dense) error {
			var buf bytes.Buffer
			if err := a.WriteCSV(&buf); err != nil {
				return err
			}
			return b.ReadCSV(&buf, As(a.Dtype()))
		}},
		{"flatbuffers", "ignored", func(a, b *Dense) error {
			buf, err := a.FBEncode()
			if err != nil {
				return err
			}
			return b.FBDecode(buf)
		}},
		{"protobuf", "ignored", func(a, b *Dense) error {
			buf, err := a.PBEncode()
			if err != nil {
				return err
			}
			return b.PBDecode(buf)
		}},
	}
	for _, format := range formats {
		for layout, makeTensor := range layouts {
			for _, dt := range []Dtype{Float64, Int32} {
				for _, shape := range []Shape{{4}, {3, 4}, {1, 3}, {3, 1}, {2, 3, 4}} {
					if format.name == "csv" && len(shape) != 2 {
						continue
					}
					for _, masked := range []bool{false, true} {
						id := fmt.Sprintf("%v of %v %v %v, masked=%v", format.name, layout, dt, shape, masked)
						a := makeTensor(dt, shape)
						if !a.Shape().Eq(shape) {
							t.Fatalf("%v: unexpected shape %v", id, a.Shape())
						}
						if masked {
							a.mask = make([]bool, a.len())
						}
						values := New(WithBacking(Range(dt, 1, 1+shape.TotalSize())))
						for i := 0; i < shape.TotalSize(); i++ {
							if err := a.SetAt(values.Get(i), coordOf(shape, i)...); err != nil {
								t.Fatal(err)
							}
							if err := a.SetMaskAt(i%3 == 0, coordOf(shape, i)...); err != nil {
								t.Fatal(err)
							}
						}

						got := new(Dense)
						if err := format.do(a, got); err != nil {
							t.Errorf("%v: %v", id, err)
							continue
						}
						if !got.Shape().Eq(shape) || got.Dtype() != dt {
							t.Errorf("%v: got a tensor of %v with shape %v", id, got.Dtype(), got.Shape())
							continue
						}
						if keeps := masked && format.mask == "kept"; got.IsMasked() != keeps {
							t.Errorf("%v: want a mask: %v, got %v", id, keeps, got.IsMasked())
							continue
						}
						for i := 0; i < shape.TotalSize(); i++ {
							coord := coordOf(shape, i)
							want := values.Get(i)
							if masked && format.mask == "filled" && i%3 == 0 {
								want = a.FillValue()
							}
							if x, err := got.At(coord...); err != nil || x != want {
								t.Errorf("%v: want %v at %v, got %v, %v", id, want, coord, x, err)
								break
							}
							if !got.IsMasked() {
								continue
							}
							if m, err := got.MaskAt(coord...); err != nil || m != (i%3 == 0) {
								t.Errorf("%v: unexpected mask %v at %v, %v", id, m, coord, err)
								break
							}
						}
					}
				}
			}
		}
	}
}

type failingWriter struct{}

func (failingWriter) Write(p []byte) (int, error) { return 0, errors.New("no space left") }

func TestWrite_error(t *testing.T) {
	a := New(WithShape(3, 1), WithBacking([]float64{1, 2, 3}))
	if err := a.WriteCSV(failingWriter{}); err == nil {
		t.Error("expected the error of the writer from WriteCSV")
	}
	if err := a.WriteNpy(failingWriter{}); err == nil {
		t.Error("expected the error of the writer from WriteNpy")
	}
}

// loading replaces everything in a tensor, including its layout and mask
func TestLoad_existingTensors(t *testing.T) {
	parent := New(WithShape(4, 4), WithBacking(Range(Float64, 0, 16)))
	targets := map[string]func() *Dense{
		"col major": func() *Dense { return New(WithShape(2, 5), Of(Float32), AsFortran(nil)) },
		"masked": func() *Dense {
			return New(WithBacking([]float64{1, 2, 3, 4, 5, 6}, []bool{true, true, true, true, true, true}))
		},
		"transposed": func() *Dense {
			T := New(WithShape(3, 2), Of(Float64))
			if err := T.T(); err != nil {
				t.Fatal(err)
			}
			return T
		},
		"view": func() *Dense {
			view, err := parent.Slice(makeRS(0, 2), makeRS(0, 3))
			if err != nil {
				t.Fatal(err)
			}
			return view.(*Dense)
		},
	}
	want := New(WithShape(2, 3), WithBacking([]float64{1, 2, 3, 4, 5, 6}))
	for _, source := range []*Dense{want, New(WithShape(2, 3), AsFortran([]float64{1, 2, 3, 4, 5, 6}))} {
		var asGob, asNpy, asCSV bytes.Buffer
		if err := gob.NewEncoder(&asGob).Encode(source); err != nil {
			t.Fatal(err)
		}
		if err := source.WriteNpy(&asNpy); err != nil {
			t.Fatal(err)
		}
		if err := source.WriteCSV(&asCSV); err != nil {
			t.Fatal(err)
		}
		asFB, err := source.FBEncode()
		if err != nil {
			t.Fatal(err)
		}
		asPB, err := source.PBEncode()
		if err != nil {
			t.Fatal(err)
		}
		loaders := map[string]func(got *Dense) error{
			"gob":         func(got *Dense) error { return gob.NewDecoder(bytes.NewReader(asGob.Bytes())).Decode(got) },
			"npy":         func(got *Dense) error { return got.ReadNpy(bytes.NewReader(asNpy.Bytes())) },
			"csv":         func(got *Dense) error { return got.ReadCSV(bytes.NewReader(asCSV.Bytes())) },
			"flatbuffers": func(got *Dense) error { return got.FBDecode(asFB) },
			"protobuf":    func(got *Dense) error { return got.PBDecode(asPB) },
		}
		for name, load := range loaders {
			for targetName, target := range targets {
				got := target()
				if err := load(got); err != nil {
					t.Errorf("%v into a %v tensor: %v", name, targetName, err)
					continue
				}
				if !got.Shape().Eq(want.Shape()) || got.IsMasked() || got.IsView() || got.Dtype() != Float64 {
					t.Errorf("%v into a %v tensor: got shape %v, type %v, mask %v, view %v", name, targetName, got.Shape(), got.Dtype(), got.IsMasked(), got.IsView())
					continue
				}
				for i := 0; i < 6; i++ {
					w, _ := want.At(i/3, i%3)
					if x, err := got.At(i/3, i%3); err != nil || x != w {
						t.Errorf("%v into a %v tensor: want %v at %d, got %v, %v", name, targetName, w, i, x, err)
						break
					}
				}
			}
		}
	}
	for i, x := range parent.Data().([]float64) {
		if x != float64(i) {
			t.Fatalf("the parent of a view changed: %v", parent.Data())
		}
	}
}

// If a tensor cannot be loaded, then the one that it was loaded into does not change.
func TestLoad_errors(t *testing.T) {
	source := New(WithShape(2, 3), WithBacking([]float64{1, 2, 3, 4, 5, 6}))
	var asGob, asNpy bytes.Buffer
	if err := gob.NewEncoder(&asGob).Encode(source); err != nil {
		t.Fatal(err)
	}
	if err := source.WriteNpy(&asNpy); err != nil {
		t.Fatal(err)
	}
	encoded, err := source.GobEncode()
	if err != nil {
		t.Fatal(err)
	}
	loaders := map[string]func(got *Dense) error{
		"gob": func(got *Dense) error { return got.GobDecode(encoded[:len(encoded)-10]) },
		"npy": func(got *Dense) error { return got.ReadNpy(bytes.NewReader(asNpy.Bytes()[:asNpy.Len()-10])) },
		"npy, fortran order": func(got *Dense) error {
			return got.ReadNpy(bytes.NewReader(bytes.Replace(asNpy.Bytes(), []byte("False"), []byte("True "), 1)))
		},
		"csv":      func(got *Dense) error { return got.ReadCSV(bytes.NewReader([]byte("1,2\n3,x\n"))) },
		"protobuf": func(got *Dense) error { return got.PBDecode([]byte{0xff, 0xff}) },
	}
	for name, load := range loaders {
		got := New(WithShape(2, 2), WithBacking([]float32{7, 8, 9, 10}, []bool{false, true, false, false}))
		if err := load(got); err == nil {
			t.Errorf("%v: expected an error", name)
		}
		if !got.Shape().Eq(Shape{2, 2}) || got.Dtype() != Float32 || !got.IsMasked() {
			t.Errorf("%v: the tensor changed: shape %v, type %v, mask %v", name, got.Shape(), got.Dtype(), got.Mask())
			continue
		}
		for i, want := range []float32{7, 8, 9, 10} {
			if got.Get(i) != want {
				t.Errorf("%v: want %v at %d, got %v", name, want, i, got.Get(i))
			}
		}
	}
}
