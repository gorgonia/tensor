package tensor

import (
	"bytes"
	"fmt"
	"reflect"
	"runtime"
	"testing"
)

type elemWithPointers struct {
	id   int64
	name string
	next *int
}

// The garbage collector has to see the pointers in the elements of a tensor, or it frees the memory that they point to.
func TestElementsWithPointers(t *testing.T) {
	// every element is in memory of its own, which nothing else points to
	newInt := func(i int) *int { return &[]int{i}[0] }
	types := []struct {
		name string
		dt   Dtype
		make func(i int) interface{}
		str  func(x interface{}) string // the value that an element should have
	}{
		{"string", String, func(i int) interface{} { return fmt.Sprintf("element %d", i) },
			func(x interface{}) string { return x.(string) }},
		{"pointer", Dtype{reflect.TypeOf(new(int))}, func(i int) interface{} { return newInt(i) },
			func(x interface{}) string { return fmt.Sprintf("element %d", *x.(*int)) }},
		{"struct", Dtype{reflect.TypeOf(elemWithPointers{})}, func(i int) interface{} {
			return elemWithPointers{int64(i), fmt.Sprintf("element %d", i), newInt(i)}
		}, func(x interface{}) string {
			e := x.(elemWithPointers)
			if e.name != fmt.Sprintf("element %d", *e.next) || e.id != int64(*e.next) {
				return fmt.Sprintf("%d %q %d", e.id, e.name, *e.next)
			}
			return e.name
		}},
	}
	must := func(T Tensor, err error) *Dense {
		if err != nil {
			panic(err)
		}
		return T.(*Dense)
	}
	const rows, cols = 40, 30
	// in all the operations, element (i, j) of the result is element want(i, j) of the original
	same := func(i, j int) int { return i*cols + j }
	ops := []struct {
		name string
		f    func(T *Dense) *Dense
		want func(i, j int) int
	}{
		{"New", func(T *Dense) *Dense { return T }, same},
		{"Clone", func(T *Dense) *Dense { return T.Clone().(*Dense) }, same},
		{"Transpose", func(T *Dense) *Dense { return must(Transpose(T)) }, func(i, j int) int { return same(j, i) }},
		{"Materialize", func(T *Dense) *Dense {
			return must(T.Slice(makeRS(1, rows), makeRS(1, cols, 2))).Materialize().(*Dense)
		}, func(i, j int) int { return same(i+1, 2*j+1) }},
		{"Concat", func(T *Dense) *Dense { return must(Concat(1, T, T)) }, func(i, j int) int { return same(i, j%cols) }},
		{"Repeat", func(T *Dense) *Dense { return must(Repeat(T, 0, 2)) }, func(i, j int) int { return same(i/2, j) }},
		{"Repeat last axis", func(T *Dense) *Dense { return must(Repeat(T, 1, 2)) }, func(i, j int) int { return same(i, j/2) }},
		{"Stack views", func(T *Dense) *Dense {
			a, b := must(T.Slice(nil, ss(3))), must(T.Slice(nil, ss(5)))
			return must(a.Stack(1, b))
		}, func(i, j int) int { return same(i, 3+2*j) }},
	}
	for _, typ := range types {
		for _, op := range ops {
			t.Run(typ.name+"/"+op.name, func(t *testing.T) {
				defer func() {
					if r := recover(); r != nil {
						t.Fatalf("panic: %v", r)
					}
				}()
				T := New(Of(typ.dt), WithShape(rows, cols))
				for i := 0; i < T.Size(); i++ {
					T.Set(i, typ.make(i))
				}
				got := op.f(T)
				T = nil

				// free what is not seen, and use the memory for something else
				var other []interface{}
				for n := 0; n < 3; n++ {
					runtime.GC()
					for i := 0; i < 3*rows*cols; i++ {
						other = append(other, typ.make(-i-1))
					}
				}
				for i := 0; i < got.Shape()[0]; i++ {
					for j := 0; j < got.Shape()[1]; j++ {
						x, err := got.At(i, j)
						if err != nil {
							t.Fatal(err)
						}
						if s, want := typ.str(x), fmt.Sprintf("element %d", op.want(i, j)); s != want {
							t.Fatalf("want %q at (%d, %d), got %q", want, i, j, s)
						}
					}
				}
				runtime.KeepAlive(other)
			})
		}
	}
}

// What is serialized has to be the strings, not their addresses, which mean nothing to another process.
func TestSerializeStrings(t *testing.T) {
	want := []string{"", "a", "çà", "a string that is longer", "\x00", "f"}
	codecs := []struct {
		name   string
		encode func(T *Dense) ([]byte, error)
		decode func(T *Dense, buf []byte) error
	}{
		{"FB", (*Dense).FBEncode, (*Dense).FBDecode},
		{"PB", (*Dense).PBEncode, (*Dense).PBDecode},
	}
	for _, codec := range codecs {
		t.Run(codec.name, func(t *testing.T) {
			T := New(WithShape(2, 3), WithBacking(append([]string(nil), want...)))
			buf, err := codec.encode(T)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Contains(buf, []byte(want[3])) {
				t.Error("the strings are not in the serialized data")
			}
			T.Memset("changed")

			got := new(Dense)
			if err = codec.decode(got, buf); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got.Data(), want) || !got.Shape().Eq(Shape{2, 3}) {
				t.Errorf("want %q, got %q with shape %v", want, got.Data(), got.Shape())
			}

			pointers := New(Of(Dtype{reflect.TypeOf(new(int))}), WithShape(2))
			if _, err = codec.encode(pointers); err == nil {
				t.Error("expected an error for pointers")
			}
		})
	}

	T := New(Of(String), WithShape(2))
	for _, data := range []string{"", "\x01", "\x01a", "\x01a\x05b", "\x01a\x01bc", "\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01"} {
		if err := T.setSerializedData([]byte(data)); err == nil {
			t.Errorf("expected an error for %q", data)
		}
	}
}
