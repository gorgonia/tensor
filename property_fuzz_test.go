package tensor

import (
	"fmt"
	"math/rand"
	"os"
	"strconv"
	"testing"
)

// propertyInputs is the number of inputs for every check in the usual tests. They are always the same ones, so that a test
// cannot fail because of a change that has nothing to do with it. The fuzz tests look for new ones.
const propertyInputs = 4000

// testProperty runs a check with pseudorandom inputs. PROPERTY_SEED and PROPERTY_INPUTS select other ones.
func testProperty(t *testing.T, check func(t testing.TB, data []byte)) {
	if isKnown("unaligned floats") {
		t.Skip("some of the inputs crash the program")
	}
	seed, n := propertyEnv("PROPERTY_SEED", 1), propertyEnv("PROPERTY_INPUTS", propertyInputs)
	failures := 0
	for i := 0; i < n; i++ {
		r := rand.New(rand.NewSource(int64(seed)*1000003 + int64(i)))
		data := make([]byte, r.Intn(400))
		r.Read(data)
		ok := t.Run(fmt.Sprint(i), func(t *testing.T) { check(t, data) })
		if !ok {
			if failures++; failures == propertyEnv("PROPERTY_FAILURES", 5) {
				t.Fatalf("stopped after %d failures", failures)
			}
		}
	}
}

func propertyEnv(name string, value int) int {
	if s := os.Getenv(name); s != "" {
		x, err := strconv.Atoi(s)
		if err != nil {
			panic(name + " must be an integer: " + err.Error())
		}
		return x
	}
	return value
}

func fuzzProperty(f *testing.F, check func(t testing.TB, data []byte)) {
	if isKnown("unaligned floats") {
		f.Skip("some of the inputs crash the program")
	}
	for i := 0; i < 20; i++ {
		r := rand.New(rand.NewSource(int64(i)))
		data := make([]byte, 20*i)
		r.Read(data)
		f.Add(data)
	}
	f.Fuzz(func(t *testing.T, data []byte) { check(t, data) })
}

func TestProperty_elementwise(t *testing.T) { testProperty(t, checkElementwise) }
func FuzzElementwise(f *testing.F)          { fuzzProperty(f, checkElementwise) }

func TestProperty_views(t *testing.T) { testProperty(t, checkViews) }
func FuzzViews(f *testing.F)          { fuzzProperty(f, checkViews) }

func TestProperty_rearranging(t *testing.T) { testProperty(t, checkRearranging) }
func FuzzRearranging(f *testing.F)          { fuzzProperty(f, checkRearranging) }

func TestProperty_products(t *testing.T) { testProperty(t, checkProducts) }
func FuzzProducts(f *testing.F)          { fuzzProperty(f, checkProducts) }

func TestProperty_reductions(t *testing.T) { testProperty(t, checkReductions) }
func FuzzReductions(f *testing.F)          { fuzzProperty(f, checkReductions) }

func TestProperty_formats(t *testing.T) { testProperty(t, checkFormats) }
func FuzzFormats(f *testing.F)          { fuzzProperty(f, checkFormats) }

func TestProperty_invalid(t *testing.T) { testProperty(t, checkInvalid) }
func FuzzInvalid(f *testing.F)          { fuzzProperty(f, checkInvalid) }

func TestProperty_masks(t *testing.T) { testProperty(t, checkMasks) }
func FuzzMasks(f *testing.F)          { fuzzProperty(f, checkMasks) }
