package tensor

import (
	"fmt"
	"math"
	"strings"
	"sync"
	"testing"

	"github.com/pkg/errors"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func testNormVal(T *Dense, ord NormOrder, want float64) error {
	retVal, err := T.Norm(ord)
	if err != nil {
		err = errors.Wrap(err, "testNormVal")
		return err
	}

	if !retVal.IsScalar() {
		return errors.New("Expected Scalar")
	}

	got := retVal.ScalarValue().(float64)
	if !closef64(want, got) && !(math.IsNaN(want) && alikef64(want, got)) {
		return errors.New(fmt.Sprintf("Norm %v, Backing %v: Want %f, got %f instead", ord, T.Data(), want, got))
	}
	return nil
}

func TestTensor_Norm(t *testing.T) {
	var T *Dense
	var err error
	var backing, backing1, backing2 []float64
	var corrects map[NormOrder]float64
	var wrongs []NormOrder

	// empty
	backing = make([]float64, 0)
	T = New(WithBacking(backing))
	//TODO

	// vecktor
	backing = []float64{1, 2, 3, 4}
	backing1 = []float64{-1, -2, -3, -4}
	backing2 = []float64{-1, 2, -3, 4}

	corrects = map[NormOrder]float64{
		UnorderedNorm(): math.Pow(30, 0.5),               // Unordered
		FrobeniusNorm(): math.Pow(30, 0.5),               // Frobenius
		InfNorm():       4,                               // Inf
		NegInfNorm():    1,                               // -Inf
		Norm(0):         4,                               // 0
		Norm(1):         10,                              // 1
		Norm(-1):        12.0 / 25.0,                     // -1
		Norm(2):         math.Pow(30, 0.5),               // 2
		Norm(-2):        math.Pow((205.0 / 144.0), -0.5), // -2
	}

	backings := [][]float64{backing, backing1, backing2}
	for ord, want := range corrects {
		for _, b := range backings {
			T = New(WithShape(len(backing)), WithBacking(b))
			if err = testNormVal(T, ord, want); err != nil {
				t.Error(errors.Cause(err))
			}
		}
	}

	// 2x2 mat
	backing = []float64{1, 3, 5, 7}
	corrects = map[NormOrder]float64{
		UnorderedNorm(): math.Pow(84, 0.5),   // Unordered
		FrobeniusNorm(): math.Pow(84, 0.5),   // Frobenius
		NuclearNorm():   10,                  // Nuclear
		InfNorm():       12,                  // Inf
		NegInfNorm():    4,                   // -Inf
		Norm(1):         10,                  // 1
		Norm(-1):        6,                   // -1
		Norm(2):         9.1231056256176615,  // 2
		Norm(-2):        0.87689437438234041, // -2
	}

	T = New(WithShape(2, 2), WithBacking(backing))
	for ord, want := range corrects {
		if err = testNormVal(T, ord, want); err != nil {
			t.Errorf("ORD %v: %v", ord, err)
		}
	}

	// impossible values
	wrongs = []NormOrder{
		Norm(-3),
		Norm(0),
	}
	for _, ord := range wrongs {
		if err = testNormVal(T, ord, math.NaN()); err == nil {
			t.Errorf("Expected an error when finding norm of order %v", ord)
		}
	}

	// 3x3 mat
	// this test is added because the 2x2 example happens to have equal nuclear norm and induced 1-norm.
	// the 1/10 scaling factor accommodates the absolute tolerance used.
	backing = []float64{0.1, 0.2, 0.3, 0.6, 0, 0.5, 0.3, 0.2, 0.1}
	corrects = map[NormOrder]float64{
		FrobeniusNorm(): (1.0 / 10.0) * math.Pow(89, 0.5),
		NuclearNorm():   1.3366836911774836,
		InfNorm():       1.1,
		NegInfNorm():    0.6,
		Norm(1):         1,
		Norm(-1):        0.4,
		Norm(2):         0.88722940323461277,
		Norm(-2):        0.19456584790481812,
	}

	T = New(WithShape(3, 3), WithBacking(backing))
	for ord, want := range corrects {
		if err = testNormVal(T, ord, want); err != nil {
			t.Error(err)
		}
	}
}

func TestTensor_Norm_Axis(t *testing.T) {
	assert := assert.New(t)
	var T, s, expected, retVal *Dense
	var sliced Tensor
	var err error
	var backing []float64
	var ords []NormOrder

	t.Log("Vector Norm Tests: compare the use of axis with computing of each row or column separately")
	ords = []NormOrder{
		UnorderedNorm(),
		InfNorm(),
		NegInfNorm(),
		Norm(-1),
		Norm(0),
		Norm(1),
		Norm(2),
		Norm(3),
	}

	backing = []float64{1, 2, 3, 4, 5, 6}
	T = New(WithShape(2, 3), WithBacking(backing))

	for _, ord := range ords {
		var expecteds []*Dense
		for k := 0; k < T.Shape()[1]; k++ {
			sliced, _ = T.Slice(nil, ss(k))
			s = sliced.(View).Materialize().(*Dense)
			expected, _ = s.Norm(ord)
			expecteds = append(expecteds, expected)
		}

		if retVal, err = T.Norm(ord, 0); err != nil {
			t.Error(err)
			continue
		}

		assert.Equal(len(expecteds), retVal.Shape()[0])
		for i, e := range expecteds {
			sliced, _ = retVal.Slice(ss(i))
			sliced = sliced.(View).Materialize()
			if !allClose(e.Data(), sliced.Data()) {
				t.Errorf("Axis = 0; Ord = %v; Expected %v. Got %v instead. ret %v, i: %d", ord, e.Data(), sliced.Data(), retVal, i)
			}
		}

		// reset and do axis = 1

		expecteds = expecteds[:0]
		for k := 0; k < T.Shape()[0]; k++ {
			sliced, _ = T.Slice(ss(k))
			s = sliced.(*Dense)
			expected, _ = s.Norm(ord)
			expecteds = append(expecteds, expected)
		}
		if retVal, err = T.Norm(ord, 1); err != nil {
			t.Error(err)
			continue
		}

		assert.Equal(len(expecteds), retVal.Shape()[0])
		for i, e := range expecteds {
			sliced, _ = retVal.Slice(ss(i))
			sliced = sliced.(View).Materialize().(*Dense)
			if !allClose(e.Data(), sliced.Data()) {
				t.Errorf("Axis = 1; Ord = %v; Expected %v. Got %v instead", ord, e.Data(), sliced.Data())
			}
		}
	}

	t.Log("Matrix Norms")

	ords = []NormOrder{
		UnorderedNorm(),
		FrobeniusNorm(),
		InfNorm(),
		NegInfNorm(),
		Norm(-2),
		Norm(-1),
		Norm(1),
		Norm(2),
	}

	axeses := [][]int{
		{0, 0},
		{0, 1},
		{0, 2},
		{1, 0},
		{1, 1},
		{1, 2},
		{2, 0},
		{2, 1},
		{2, 2},
	}

	backing = Range(Float64, 1, 25).([]float64)
	T = New(WithShape(2, 3, 4), WithBacking(backing))

	dims := T.Dims()
	for _, ord := range ords {
		for _, axes := range axeses {
			rowAxis := axes[0]
			colAxis := axes[1]

			if rowAxis < 0 {
				rowAxis += dims
			}
			if colAxis < 0 {
				colAxis += dims
			}

			if rowAxis == colAxis {

			} else {
				kthIndex := dims - (rowAxis + colAxis)
				var expecteds []*Dense

				for k := 0; k < T.Shape()[kthIndex]; k++ {
					var slices []Slice
					for s := 0; s < kthIndex; s++ {
						slices = append(slices, nil)
					}
					slices = append(slices, ss(k))
					sliced, _ = T.Slice(slices...)
					if rowAxis > colAxis {
						sliced.T()
					}
					sliced = sliced.(View).Materialize().(*Dense)
					s = sliced.(*Dense)
					expected, _ = s.Norm(ord)
					expecteds = append(expecteds, expected)
				}

				if retVal, err = T.Norm(ord, rowAxis, colAxis); err != nil {
					t.Error(err)
					continue
				}

				for i, e := range expecteds {
					sliced, _ = retVal.Slice(ss(i))
					assert.Equal(e.Data(), sliced.Data(), "ord %v, rowAxis: %v, colAxis %v", ord, rowAxis, colAxis)
				}
			}
		}
	}

}

// The Frobenius norm of vectors is the one of order 2, like in PyTorch. There is no nuclear norm of vectors.
func TestTensor_Norm_frobeniusAlongAxis(t *testing.T) {
	for _, dt := range []Dtype{Float64, Float32} {
		T := New(WithShape(2, 3), WithBacking(Range(dt, 0, 6)))
		for axis := 0; axis < 2; axis++ {
			want, err := T.Norm(Norm(2), axis)
			require.NoError(t, err)
			got, err := T.Norm(FrobeniusNorm(), axis)
			require.NoError(t, err)
			assert.Equal(t, want.Data(), got.Data())
			_, err = T.Norm(NuclearNorm(), axis)
			assert.Error(t, err)
		}
	}
}

// Run with the race detector. The shape of the tensor changed while its norm was calculated.
func TestTensor_Norm_concurrent(t *testing.T) {
	T := New(WithShape(20, 30), WithBacking(Range(Float64, 0, 600)))
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 50; j++ {
				if _, err := T.Norm(UnorderedNorm()); err != nil || !T.Shape().Eq(Shape{20, 30}) {
					t.Errorf("the shape is %v, error %v", T.Shape(), err)
					return
				}
			}
		}()
	}
	wg.Wait()
}

func TestDense_ReadCSV_empty(t *testing.T) {
	for _, in := range []string{"", "\n", "\n\n"} {
		T := New(FromScalar(1.0))
		require.NoError(t, T.ReadCSV(strings.NewReader(in), As(Int)))
		assert.Equal(t, Shape{0, 0}, T.Shape())
		assert.Equal(t, Int, T.Dtype())
		assert.Equal(t, []int{}, T.Data())
	}
}
