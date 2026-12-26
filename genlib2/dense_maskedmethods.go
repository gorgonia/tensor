package main

import (
	"fmt"
	"io"
	"reflect"
	"text/template"
)

var maskcmpMethods = []struct {
	Name     string
	Desc     string
	NumArgs  int
	CmpFn    string
	ReqFloat bool
	Kinds    []reflect.Kind
}{
	{"MaskedEqual", "equal to ", 1, "a == x", false, nil},
	{"MaskedNotEqual", "not equal to ", 1, "a != x", false, nil},
	{"MaskedValues", " equal to ", 3, "math.Abs(float64(a-x)) <= delta", true, nil},
	{"MaskedGreater", " greater than ", 1, "a > x", false, nil},
	{"MaskedGreaterEqual", " greater than or equal to ", 1, "a >= x", false, nil},
	{"MaskedLess", " less than ", 1, "a < x", false, nil},
	{"MaskedLessEqual", " less than or equal to ", 1, "a <= x", false, nil},
	{"MaskedInside", " inside range of ", 2, "(a >= x) && (a <= y)", false, nil},
	{"MaskedOutside", " outside range of ", 2, "(a < x) || (a > y)", false, nil},
}

const maskCmpMethodRaw = `// {{.Name}} sets the mask to true where the corresponding data is {{.Desc}} val
// Any values must be the same type as the tensor
{{if eq .Name "MaskedValues" -}}
//
// val2 is the relative tolerance, and val3 the absolute tolerance, which is 1e-8 by default. Like in NumPy, an element a is
// masked if |a - val1| <= val3 + val2*|val1|.
{{end -}}
func (t *Dense) {{.Name}}({{if ge .NumArgs 1 -}} val1 interface{} {{end}} {{if ge .NumArgs 2 -}} , val2 interface{} {{end}}  {{if ge .NumArgs 3 -}} , val3 ...interface{}{{end}})(err error){
	{{$numargs := .NumArgs -}}
	{{$name := .Name -}}
	{{$fn := .CmpFn -}}
	{{$reqFloat := .ReqFloat -}}
	{{$equality := or (eq .Name "MaskedEqual") (eq .Name "MaskedNotEqual") -}}
	if err = t.checkMaskValues("{{.Name}}", {{if .ReqFloat}}floatTypes{{else if $equality}}eqTypes{{else}}ordTypes{{end}}, {{if ge .NumArgs 3}}append([]interface{}{val1, val2}, val3...)...{{else if ge .NumArgs 2}}val1, val2{{else}}val1{{end}}); err != nil {
		return err
	}
	if !t.IsMasked() {
		t.makeMask()
	}

	switch t.t.Kind(){
	{{range .Kinds -}}
	{{if isParameterized . -}}
	{{else if and $reqFloat (isntFloat .) -}}
	{{else if and (not (isOrd .)) (not $equality) -}}
	{{else -}}
		case reflect.{{reflectKind .}}:
			data := t.{{sliceOf .}}
			mask := t.mask
			x := val1.({{asType .}})
			{{if ge $numargs 2 -}} y := val2.({{asType .}})
			{{end -}}
			{{if ge $numargs 3 -}}
			delta := 1.0e-8
			if len(val3) > 0 {
				delta = float64(val3[0].({{asType .}}))
			}
			delta += float64(y)*math.Abs(float64(x))
			{{end -}}
			if t.RequiresIterator() {
				// the elements between the ones of a view belong to other tensors
				it := newFlatIterator(&t.AP)
				for i, err := it.Next(); err == nil; i, err = it.Next() {
					a := data[i]
					mask[i] = ({{$fn}}) || (mask[i] && !t.maskIsSoft)
				}
				return nil
			}
			if t.maskIsSoft{
				for i := range data {
					a := data[i]
					mask[i] = ({{$fn}})
				}
			} else {
				for i := range data {
					a := data[i]
					mask[i] = mask[i] || ({{$fn}})
				}
			}
	{{end -}}
	{{end -}}
	}
	return nil
}
`

var (
	maskCmpMethod *template.Template
)

func init() {
	maskCmpMethod = template.Must(template.New("maskcmpmethod").Funcs(funcs).Parse(maskCmpMethodRaw))
}

func generateDenseMaskedMethods(f io.Writer, generic Kinds) {
	for _, mm := range maskcmpMethods {
		mm.Kinds = generic.Kinds
		fmt.Fprintf(f, "/* %s */ \n\n", mm.Name)
		maskCmpMethod.Execute(f, mm)

	}
}
