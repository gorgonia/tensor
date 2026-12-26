package tensor

import (
	"bytes"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
)

type namedFloat float64

type unusualStruct struct {
	A int
	B string
}

var errWrongResult = errors.New("wrong result")

// Operations return an error for the types that they do not support, instead of panicking.
func TestUnusualTypes(t *testing.T) {
	one := 1
	backings := map[string]interface{}{
		"named":     []namedFloat{1, 2, 3, 4, 5, 6},
		"struct":    []unusualStruct{{1, "a"}, {2, "b"}, {3, "c"}, {4, "d"}, {5, "e"}, {6, "f"}},
		"pointer":   []*int{&one, &one, nil, &one, nil, &one},
		"slice":     [][]int{{1}, {2}, nil, {4}, {5}, {6}},
		"interface": []interface{}{1, "a", nil, 2.0, 5, 6},
		"string":    []string{"a", "b", "c", "d", "e", "f"},
		"bool":      []bool{true, false, true, false, true, true},
		"uintptr":   []uintptr{1, 2, 3, 4, 5, 6},
	}
	second := func(_ interface{}, err error) error { return err }
	ops := map[string]func(d *Dense) error{
		"Add":                         func(d *Dense) error { return second(Add(d, d)) },
		"Pow":                         func(d *Dense) error { return second(Pow(d, d.Get(0))) },
		"Add of a scalar":             func(d *Dense) error { return second(Add(d, d.Get(0))) },
		"Mul of a scalar on the left": func(d *Dense) error { return second(Mul(d.Get(0), d)) },
		"Mod":                         func(d *Dense) error { return second(Mod(d, d)) },
		"Gt":                          func(d *Dense) error { return second(Gt(d, d)) },
		"Gt of a scalar":              func(d *Dense) error { return second(Gt(d, d.Get(0))) },
		"ElEq":                        func(d *Dense) error { return second(ElEq(d, d)) },
		"ElEq of a scalar":            func(d *Dense) error { return second(ElEq(d, d.Get(0))) },
		"ElNe as the same type":       func(d *Dense) error { return second(ElNe(d, d, AsSameType())) },
		"Neg":                         func(d *Dense) error { return second(Neg(d)) },
		"Abs":                         func(d *Dense) error { return second(Abs(d)) },
		"Sqrt":                        func(d *Dense) error { return second(Sqrt(d)) },
		"Clamp":                       func(d *Dense) error { return second(Clamp(d, d.Get(0), d.Get(1))) },
		"MaxBetween":                  func(d *Dense) error { return second(MaxBetween(d, d)) },
		"MinBetween of a scalar":      func(d *Dense) error { return second(MinBetween(d, d.Get(0))) },
		"Sum":                         func(d *Dense) error { return second(Sum(d)) },
		"Sum along an axis":           func(d *Dense) error { return second(Sum(d, 0)) },
		"Max":                         func(d *Dense) error { return second(d.Max()) },
		"Min along an axis":           func(d *Dense) error { return second(d.Min(1)) },
		"Argmax":                      func(d *Dense) error { return second(Argmax(d, 0)) },
		"Argmax of all axes":          func(d *Dense) error { return second(Argmax(d, AllAxes)) },
		"MatMul":                      func(d *Dense) error { return second(MatMul(d, d)) },
		"Dot":                         func(d *Dense) error { return second(Dot(d, d)) },
		"Outer":                       func(d *Dense) error { return second(Outer(d, d)) },
		"Contract":                    func(d *Dense) error { return second(Contract(d, d, []int{0}, []int{0})) },
		"Trace":                       func(d *Dense) error { return second(d.Trace()) },
		"Norm":                        func(d *Dense) error { return second(d.Norm(Norm(2))) },
		"Norm along an axis":          func(d *Dense) error { return second(d.Norm(Norm(2), 0)) },
		"unordered Norm":              func(d *Dense) error { return second(d.Norm(UnorderedNorm())) },
		"SVD":                         func(d *Dense) error { _, _, _, e := d.SVD(true, true); return e },
		"FMA":                         func(d *Dense) error { return second(FMA(d, d, d)) },
		"SoftMax":                     func(d *Dense) error { return second(SoftMax(d, 0)) },
		"Concat":                      func(d *Dense) error { return second(Concat(0, d, d)) },
		"Stack":                       func(d *Dense) error { return second(Stack(0, d, d)) },
		"Repeat":                      func(d *Dense) error { return second(Repeat(d, 0, 2)) },
		"Transpose":                   func(d *Dense) error { return second(Transpose(d)) },
		"Transpose in place":          func(d *Dense) error { d.T(); return d.Transpose() },
		"Diag":                        func(d *Dense) error { return second(Diag(d)) },
		"ByIndices":                   func(d *Dense) error { return second(ByIndices(d, New(WithBacking([]int{0})), 0)) },
		"ByIndicesB":                  func(d *Dense) error { return second(ByIndicesB(d, d, New(WithBacking([]int{0, 1})), 0)) },
		"Eq": func(d *Dense) error {
			if !d.Eq(d.Clone()) {
				return errWrongResult
			}
			return nil
		},
		"Format": func(d *Dense) error {
			s := fmt.Sprintf("%v|%s|%+v|%#v|%1.1f|%d|%x", d, d, d, d, d, d, d)
			if strings.Contains(s, "PANIC") {
				return errWrongResult
			}
			return nil
		},
		"WriteNpy":            func(d *Dense) error { return d.WriteNpy(&bytes.Buffer{}) },
		"WriteCSV":            func(d *Dense) error { return d.WriteCSV(&bytes.Buffer{}) },
		"GobEncode":           func(d *Dense) error { return second(d.GobEncode()) },
		"FBEncode":            func(d *Dense) error { return second(d.FBEncode()) },
		"PBEncode":            func(d *Dense) error { return second(d.PBEncode()) },
		"ToMat64":             func(d *Dense) error { return second(ToMat64(d)) },
		"MaskedEqual":         func(d *Dense) error { return d.MaskedEqual(d.Get(0)) },
		"MaskedGreater":       func(d *Dense) error { return d.MaskedGreater(d.Get(0)) },
		"MaskedValues":        func(d *Dense) error { return d.MaskedValues(d.Get(0), d.Get(0)) },
		"FillValue":           func(d *Dense) error { d.FillValue(); return nil },
		"Filled":              func(d *Dense) error { d.ResetMask(true); return second(d.Filled()) },
		"Filled with a value": func(d *Dense) error { d.ResetMask(true); return second(d.Filled(d.Get(0))) },
		"ResetMask":           func(d *Dense) error { return d.ResetMask() },
		"Memset":              func(d *Dense) error { return d.Memset(d.Get(0)) },
		"Zero":                func(d *Dense) error { d.Zero(); return nil },
		"SetAt":               func(d *Dense) error { return d.SetAt(d.Get(0), 0, 0) },
		"Apply": func(d *Dense) error {
			return second(d.Apply(reflect.MakeFunc(reflect.FuncOf([]reflect.Type{d.t.Type}, []reflect.Type{d.t.Type}, false), func(a []reflect.Value) []reflect.Value { return a }).Interface()))
		},
		"Reduce": func(d *Dense) error {
			return second(d.Reduce(reflect.MakeFunc(reflect.FuncOf([]reflect.Type{d.t.Type, d.t.Type}, []reflect.Type{d.t.Type}, false), func(a []reflect.Value) []reflect.Value { return a[:1] }).Interface(), 0, d.Get(0)))
		},
		"Clone and Materialize of a slice": func(d *Dense) error {
			s, e := d.Slice(nil, ss(0))
			if e != nil {
				return e
			}
			s.Clone()
			s.Materialize()
			return nil
		},
		"CopyTo":        func(d *Dense) error { return d.CopyTo(d.Clone().(*Dense)) },
		"SetAt of nil":  func(d *Dense) error { return d.SetAt(nil, 0, 0) },
		"Memset of nil": func(d *Dense) error { return d.Memset(nil) },
		"Add of nil":    func(d *Dense) error { return second(Add(d, nil)) },
		"Gt of nil":     func(d *Dense) error { return second(Gt(d, nil)) },
	}
	// these work for all types
	general := []string{"ByIndices", "Concat", "CopyTo", "Eq", "FillValue", "Filled with a value", "Format", "Memset", "Repeat", "ResetMask", "SetAt",
		"Clone and Materialize of a slice", "Stack", "Transpose", "Transpose in place", "Zero", "WriteCSV"}
	for _, name := range general {
		assert.Contains(t, ops, name)
	}

	for kind, backing := range backings {
		for name, op := range ops {
			func() {
				defer func() {
					if r := recover(); r != nil {
						t.Errorf("%s of a tensor of type %s: panic: %v", name, kind, r)
					}
				}()
				data := reflect.ValueOf(backing)
				data = reflect.AppendSlice(reflect.MakeSlice(data.Type(), 0, data.Len()), data) // some operations change it
				err := op(New(WithShape(2, 3), WithBacking(data.Interface())))
				if errors.Is(err, errWrongResult) {
					t.Errorf("%s of a tensor of type %s: %v", name, kind, err)
				}
				for _, works := range general {
					if name == works {
						assert.NoError(t, err, "%s of a tensor of type %s", name, kind)
					}
				}
				if strings.HasSuffix(name, "of nil") && kind != "pointer" && kind != "slice" && kind != "interface" {
					assert.Error(t, err, "%s of a tensor of type %s", name, kind)
				}
			}()
		}
	}
}
