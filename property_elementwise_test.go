package tensor

import (
	"cmp"
	"fmt"
	"math"
	"reflect"
	"testing"
)

type integer interface {
	int | int8 | int32 | int64 | uint8 | uint64
}

// reference returns the result for a pair of elements, calculated without this package. It returns nil if the operation is
// an error for these elements, and false if there is no reference for it.
func reference(op string, a, b interface{}) (interface{}, bool) {
	switch x := a.(type) {
	case float64:
		return referenceFloat(op, x, b.(float64))
	case float32:
		return referenceFloat(op, x, b.(float32))
	case int:
		return referenceInt(op, x, b.(int))
	case int8:
		return referenceInt(op, x, b.(int8))
	case int32:
		return referenceInt(op, x, b.(int32))
	case int64:
		return referenceInt(op, x, b.(int64))
	case uint8:
		return referenceInt(op, x, b.(uint8))
	case uint64:
		return referenceInt(op, x, b.(uint64))
	case complex128:
		y := b.(complex128)
		switch op {
		case "Add":
			return x + y, true
		case "Sub":
			return x - y, true
		case "ElEq":
			return x == y, true
		case "ElNe":
			return x != y, true
		}
	}
	return nil, false
}

func referenceInt[T integer](op string, a, b T) (interface{}, bool) {
	switch op {
	case "Div", "Mod":
		if b == 0 {
			return nil, true
		}
		if op == "Div" {
			return a / b, true
		}
		return a % b, true
	}
	return referenceNumber(op, a, b)
}

func referenceFloat[T float32 | float64](op string, a, b T) (interface{}, bool) {
	switch op {
	case "Div":
		return a / b, true
	case "Mod":
		return T(math.Mod(float64(a), float64(b))), true
	}
	return referenceNumber(op, a, b)
}

func referenceNumber[T cmp.Ordered](op string, a, b T) (interface{}, bool) {
	switch op {
	case "Add":
		return a + b, true
	case "Gt":
		return a > b, true
	case "Gte":
		return a >= b, true
	case "Lt":
		return a < b, true
	case "Lte":
		return a <= b, true
	case "ElEq":
		return a == b, true
	case "ElNe":
		return a != b, true
	case "MinBetween", "MaxBetween":
		// NaN is the result if it is one of the operands, like in PyTorch
		if a != a {
			return a, true
		}
		if b != b {
			return b, true
		}
		if op == "MinBetween" {
			return min(a, b), true
		}
		return max(a, b), true
	}
	return referenceSubMul(op, a, b)
}

// referenceSubMul has the operations that strings do not have.
func referenceSubMul(op string, a, b interface{}) (interface{}, bool) {
	x, y := reflect.ValueOf(a), reflect.ValueOf(b)
	r := reflect.New(x.Type()).Elem()
	switch {
	case op != "Sub" && op != "Mul":
		return nil, false
	case x.CanInt():
		if op == "Sub" {
			r.SetInt(wrap(x.Int()-y.Int(), x.Type()))
		} else {
			r.SetInt(wrap(x.Int()*y.Int(), x.Type()))
		}
	case x.CanUint():
		if op == "Sub" {
			r.SetUint(uint64(wrapUint(x.Uint()-y.Uint(), x.Type())))
		} else {
			r.SetUint(uint64(wrapUint(x.Uint()*y.Uint(), x.Type())))
		}
	default:
		if op == "Sub" {
			r.SetFloat(x.Float() - y.Float())
		} else {
			r.SetFloat(x.Float() * y.Float())
		}
	}
	return r.Interface(), true
}

func wrap(x int64, t reflect.Type) int64 {
	shift := 64 - t.Bits()
	return x << shift >> shift
}

func wrapUint(x uint64, t reflect.Type) uint64 {
	shift := 64 - t.Bits()
	return x << shift >> shift
}

type elementwiseOp struct {
	name     string
	operands int
	types    []Dtype
	isCmp    bool
	f        func(operands []interface{}, opts ...FuncOpt) (Tensor, error)
}

var (
	propertyInts     = []Dtype{Int, Int8, Int32, Int64, Uint8, Uint64}
	propertyFloats   = []Dtype{Float64, Float32}
	propertyNumbers  = append(append([]Dtype{}, propertyFloats...), propertyInts...)
	propertyComplex  = append(append([]Dtype{}, propertyNumbers...), Complex128)
	elementwiseOps   = makeElementwiseOps()
	elementwiseDests = []string{"new", "reuse", "incr", "unsafe", "reuse a", "reuse b"}
)

func makeElementwiseOps() (ops []elementwiseOp) {
	for _, op := range []struct {
		name  string
		types []Dtype
		isCmp bool
		f     func(a, b interface{}, opts ...FuncOpt) (Tensor, error)
	}{
		{"Add", propertyComplex, false, Add}, {"Sub", propertyComplex, false, Sub}, {"Mul", propertyNumbers, false, Mul},
		{"Div", propertyNumbers, false, Div}, {"Mod", propertyNumbers, false, Mod}, {"Pow", propertyFloats, false, Pow},
		{"MinBetween", propertyNumbers, false, MinBetween}, {"MaxBetween", propertyNumbers, false, MaxBetween},
		{"Gt", propertyNumbers, true, Gt}, {"Gte", propertyNumbers, true, Gte}, {"Lt", propertyNumbers, true, Lt},
		{"Lte", propertyNumbers, true, Lte}, {"ElEq", propertyComplex, true, ElEq}, {"ElNe", propertyComplex, true, ElNe},
	} {
		f := op.f
		ops = append(ops, elementwiseOp{op.name, 2, op.types, op.isCmp, func(operands []interface{}, opts ...FuncOpt) (Tensor, error) {
			return f(operands[0], operands[1], opts...)
		}})
	}
	signed := []Dtype{Float64, Float32, Int, Int8, Int32, Int64}
	for _, op := range []struct {
		name  string
		types []Dtype
		f     func(a Tensor, opts ...FuncOpt) (Tensor, error)
	}{
		{"Neg", signed, Neg}, {"Abs", signed, Abs}, {"Sign", signed, Sign}, {"Square", propertyNumbers, Square},
		{"Cube", propertyNumbers, Cube}, {"Inv", propertyFloats, Inv}, {"InvSqrt", propertyFloats, InvSqrt},
		{"Exp", propertyFloats, Exp}, {"Tanh", propertyFloats, Tanh}, {"Log", propertyFloats, Log}, {"Log2", propertyFloats, Log2},
		{"Log10", propertyFloats, Log10}, {"Sqrt", propertyFloats, Sqrt}, {"Cbrt", propertyFloats, Cbrt},
	} {
		f := op.f
		ops = append(ops, elementwiseOp{op.name, 1, op.types, false, func(operands []interface{}, opts ...FuncOpt) (Tensor, error) {
			return f(operands[0].(Tensor), opts...)
		}})
	}
	return ops
}

// wantElementwise returns the result of an operation, or an error if it should fail. Without a reference, the elements are
// calculated one by one, so at least the layouts and the loops cannot matter.
func (op elementwiseOp) want(t testing.TB, operands []model, sameType bool) (model, error) {
	a := operands[0]
	want := model{dt: a.dt, shape: a.shape, vals: make([]interface{}, len(a.vals))}
	if op.isCmp && !sameType {
		want.dt = Bool
	}
	for _, m := range operands {
		if m.mask != nil {
			want.mask = make([]bool, len(a.vals))
		}
	}
	var failed error
	for i := range a.vals {
		elements := make([]interface{}, len(operands))
		for j, m := range operands {
			elements[j] = m.vals[i]
			if m.isMasked(i) {
				want.mask[i] = true
			}
		}
		want.vals[i] = reflect.Zero(want.dt.Type).Interface()
		if want.isMasked(i) {
			continue
		}
		if op.operands == 2 {
			if x, ok := reference(op.name, elements[0], elements[1]); ok {
				if x == nil {
					failed = fmt.Errorf("%v of %v and %v is not defined", op.name, elements[0], elements[1])
					continue
				}
				if b, isBool := x.(bool); isBool && want.dt != Bool {
					x = reflect.Zero(want.dt.Type).Interface()
					if b {
						x = smallValues(want.dt)[1]
					}
				}
				want.vals[i] = x
				continue
			}
		}
		single := make([]interface{}, len(operands))
		for j, x := range elements {
			// two elements, because tensors with one element are often handled in another way
			backing := reflect.MakeSlice(reflect.SliceOf(a.dt.Type), 2, 2)
			backing.Index(0).Set(reflect.ValueOf(x))
			backing.Index(1).Set(reflect.ValueOf(x))
			single[j] = New(WithBacking(backing.Interface()))
		}
		r, err := op.f(single)
		if err != nil {
			t.Fatalf("%v of %v: %v", op.name, elements, err)
		}
		want.vals[i], _ = r.At(0)
	}
	return want, failed
}

// checkElementwise runs an operation with tensors in any layout, writes the result to any kind of destination, and checks
// the result and that nothing else changed.
func checkElementwise(t testing.TB, data []byte) {
	c := &choices{data}
	op := elementwiseOps[c.intn(len(elementwiseOps))]
	dt := op.types[c.intn(len(op.types))]
	shape := c.shape([]int{2, 1, 3, 0, 4}[c.intn(5)])
	if shape.TotalSize() > 200 {
		return
	}
	values := smallValues(dt)
	if c.bool() {
		values = edgeValues(dt)
	}
	isMasked := c.oneIn(4)
	models := make([]model, op.operands)
	operands := make([]*placed, op.operands)
	args := make([]interface{}, op.operands)
	for i := range models {
		models[i] = c.model(dt, shape, values, isMasked && c.bool())
		operands[i] = c.place(t, models[i])
		args[i] = operands[i].Dense
	}
	// one of the operands can be a scalar
	scalar := -1
	if op.operands == 2 && c.oneIn(3) {
		scalar = c.intn(2)
		x := values[c.intn(len(values))]
		models[scalar].mask = nil
		for i := range models[scalar].vals {
			models[scalar].vals[i] = x
		}
		args[scalar] = x
	}

	dest := elementwiseDests[c.intn(len(elementwiseDests))]
	sameType := op.isCmp && c.bool()
	if scalar == 0 && (dest == "reuse a" || dest == "unsafe") || (scalar == 1 || op.operands == 1) && dest == "reuse b" {
		dest = "new"
	}
	if op.isCmp && !sameType && (dest == "unsafe" || dest == "incr" || dest == "reuse a" || dest == "reuse b") {
		dest = "new" // booleans cannot be added, or written to the operands
	}
	if knownElementwise(op, dt, models) {
		return
	}
	want, wantErr := op.want(t, models, sameType)

	var opts []FuncOpt
	if sameType {
		opts = append(opts, AsSameType())
	}
	var result *placed
	switch dest {
	case "reuse", "incr":
		old := c.model(want.dt, shape, smallValuesOf(want.dt), false)
		result = c.place(t, old)
		opt := WithReuse(result.Dense)
		if dest == "incr" {
			opt = WithIncr(result.Dense)
			// nothing is added for masked elements, and the tensor does not get a mask
			for i, x := range want.vals {
				if want.isMasked(i) {
					want.vals[i] = old.vals[i]
				} else if wantErr == nil {
					want.vals[i], _ = reference("Add", old.vals[i], x)
				}
			}
			want.mask = nil
		}
		opts = append(opts, opt)
	case "unsafe":
		result = operands[0]
		opts = append(opts, UseUnsafe())
	case "reuse a":
		result = operands[0]
		opts = append(opts, WithReuse(result.Dense))
	case "reuse b":
		result = operands[1]
		opts = append(opts, WithReuse(result.Dense))
	}

	describe := func() string {
		s := fmt.Sprintf("%v, result: %v, same type: %v, scalar: %v", op.name, dest, sameType, scalar)
		for i := range models {
			s += fmt.Sprintf("\noperand %d: %v (%v)", i, models[i], operands[i].layout)
		}
		if result != nil {
			s += "\ndestination: " + result.layout
		}
		return s
	}
	got, err, panicked := catchPanic(func() (Tensor, error) { return op.f(args, opts...) })
	switch {
	case panicked != nil:
		t.Fatalf("%v\n%v", panicked, describe())
	case wantErr != nil:
		if err == nil {
			t.Fatalf("expected an error: %v\n%v", wantErr, describe())
		}
	case err != nil:
		t.Fatalf("%v\n%v", err, describe())
	default:
		if result != nil && got != Tensor(result.Dense) {
			t.Fatalf("the result is not the tensor that it should be written to\n%v", describe())
		}
		if err := compare(got, want, op.tolerance(dt, dest)); err != nil {
			t.Fatalf("%v\n%v", err, describe())
		}
	}
	for i, p := range operands {
		if err := p.changes(p == result); err != nil {
			t.Fatalf("operand %d: %v\n%v", i, err, describe())
		}
	}
	if result != nil {
		if err := result.changes(true); err != nil {
			t.Fatalf("destination: %v\n%v", err, describe())
		}
	}

	// a new result does not share memory with the operands
	if dest == "new" && err == nil && !shape.IsScalar() {
		if e := got.(*Dense).Memset(reflect.Zero(want.dt.Type).Interface()); e != nil {
			t.Fatalf("%v\n%v", e, describe())
		}
		for i, p := range operands {
			if err := p.changes(false); err != nil {
				t.Fatalf("operand %d shares memory with the result: %v\n%v", i, err, describe())
			}
		}
	}
}

// tolerance is needed for the functions that are approximated, as they can have several implementations. Some processors also
// multiply and add without rounding in between.
func (op elementwiseOp) tolerance(dt Dtype, dest string) float64 {
	switch op.name {
	case "Add", "Sub", "Mul", "MinBetween", "MaxBetween", "Neg", "Abs", "Sign":
		if dest != "incr" {
			return 0
		}
	}
	if dt == Float32 {
		return 1e-5
	}
	return 1e-13
}

func smallValuesOf(dt Dtype) []interface{} {
	if dt == Bool {
		return edgeValues(dt)
	}
	return smallValues(dt)
}

// knownElementwise is true if an operation is known to be wrong for some operands.
func knownElementwise(op elementwiseOp, dt Dtype, operands []model) bool {
	isFloat := dt == Float64 || dt == Float32
	for _, m := range operands {
		if len(m.vals) == 1 && m.isMasked(0) && isKnown("masked tensors with a single element") {
			return true
		}
		for _, x := range m.vals {
			if isFloat && (op.name == "MinBetween" || op.name == "MaxBetween") && x != x && isKnown("NaN in MinBetween and MaxBetween") {
				return true
			}
		}
	}
	if isFloat && op.name == "Div" && isKnown("division of floats by zero") {
		for _, x := range operands[1].vals {
			if reflect.ValueOf(x).Float() == 0 {
				return true
			}
		}
	}
	return false
}
