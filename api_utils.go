package tensor

import (
	"cmp"
	"math"
	"math/rand"
	"reflect"
	"sort"
)

// SortIndex is similar to numpy's argsort. It returns the indices that sort a slice in increasing order, and does not change
// the slice.
//
// It works for slices of numbers and strings, and NaNs are the last ones. Types that implement sort.Interface are sorted with
// their own Less method. It panics for other types.
// SortIndex may not be stable. Use SortIndexStable if equal elements have to stay in order.
func SortIndex(in interface{}) (out []int) {
	return sortIndex(in, sort.Slice)
}

// SortIndexStable is like SortIndex, but the indices of equal elements are in increasing order.
func SortIndexStable(in interface{}) (out []int) {
	return sortIndex(in, sort.SliceStable)
}

func sortIndex(in interface{}, sortFunc func(x interface{}, less func(i int, j int) bool)) (out []int) {
	switch list := in.(type) {
	case sort.Interface:
		out = make([]int, list.Len())
		for i := range out {
			out[i] = i
		}
		sortFunc(out, func(i, j int) bool { return list.Less(out[i], out[j]) })
		return out
	case []int:
		return sortIndexOf(list, sortFunc)
	case []int8:
		return sortIndexOf(list, sortFunc)
	case []int16:
		return sortIndexOf(list, sortFunc)
	case []int32:
		return sortIndexOf(list, sortFunc)
	case []int64:
		return sortIndexOf(list, sortFunc)
	case []uint:
		return sortIndexOf(list, sortFunc)
	case []uint8:
		return sortIndexOf(list, sortFunc)
	case []uint16:
		return sortIndexOf(list, sortFunc)
	case []uint32:
		return sortIndexOf(list, sortFunc)
	case []uint64:
		return sortIndexOf(list, sortFunc)
	case []float32:
		return sortIndexOf(list, sortFunc)
	case []float64:
		return sortIndexOf(list, sortFunc)
	case []string:
		return sortIndexOf(list, sortFunc)
	}
	panic("The slice type is not currently supported.")
}

func sortIndexOf[T cmp.Ordered](list []T, sortFunc func(x interface{}, less func(i int, j int) bool)) []int {
	out := make([]int, len(list))
	for i := range out {
		out[i] = i
	}
	sortFunc(out, func(i, j int) bool {
		a, b := list[out[i]], list[out[j]]
		return a < b || (b != b && a == a) // only NaN is not equal to itself
	})
	return out
}

// SampleIndex returns a random index of a []int, a []float64, or a *Dense of floats. The elements are the weights of the
// indices. They don't have to add up to 1.
//
// The index of a *Dense is the one in row major order, and its masked elements are never chosen. If a weight is NaN or
// infinity, its index is returned. It panics if a weight is negative, or if all of them are 0.
func SampleIndex(in interface{}) int {
	switch list := in.(type) {
	case []int:
		return sampleIndex(len(list), func(i int) float64 { return float64(list[i]) })
	case []float64:
		return sampleIndex(len(list), func(i int) float64 { return list[i] })
	case *Dense:
		mask := rowMajorMask(list)
		data, err := rowMajorOperand(list, nil)
		if err != nil {
			panic(err)
		}
		var weight func(i int) float64
		switch list.t.Kind() {
		case reflect.Float64:
			weights := data.hdr().Float64s()
			weight = func(i int) float64 { return weights[i] }
		case reflect.Float32:
			weights := data.hdr().Float32s()
			weight = func(i int) float64 { return float64(weights[i]) }
		default:
			panic("not yet implemented")
		}
		return sampleIndex(list.Size(), func(i int) float64 {
			if len(mask) > 0 && mask[i] {
				return 0
			}
			return weight(i)
		})
	default:
		panic("Not yet implemented")
	}
}

func sampleIndex(n int, weight func(i int) float64) int {
	var largest float64
	last := -1 // the last index that can be chosen
	for i := 0; i < n; i++ {
		w := weight(i)
		if math.IsNaN(w) || math.IsInf(w, 0) {
			return i
		}
		if w < 0 {
			panic("Cannot sample an index with a negative weight")
		}
		if w > 0 {
			last = i
		}
		largest = math.Max(largest, w)
	}
	if last < 0 {
		panic("Cannot sample an index if no weight is larger than 0")
	}

	// the weights are divided by the largest one, because their sum can be too large for a float64
	var total float64
	for i := 0; i <= last; i++ {
		total += weight(i) / largest
	}
	r := rand.Float64() * total
	var sum float64
	for i := 0; i < last; i++ {
		if sum += weight(i) / largest; sum > r {
			return i
		}
	}
	return last // sum can be a bit less than total because of the rounding
}
