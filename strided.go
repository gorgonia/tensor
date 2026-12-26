package tensor

import (
	"reflect"

	"gorgonia.org/tensor/internal/storage"
)

// strided.go contains loops that walk access patterns directly. Going through an Iterator costs an
// interface call per element, which dominates the cost of simply moving data around.

// transposeBlock is the side length of the tiles used by permuteInto.
const transposeBlock = 16

// stridedAP returns the AP that an iterator walks, if the iterator is a plain, forward, unstarted n-dimensional
// *FlatIterator. In every other case ok is false, and the iterator itself has to be used.
func stridedAP(it Iterator) (ap *AP, ok bool) {
	fi, ok := it.(*FlatIterator)
	if !ok || fi.done || fi.reverse || fi.outerFirst || fi.isScalar || fi.isVector || fi.nextIndex != 0 {
		return nil, false
	}
	if len(fi.shape) == 0 || len(fi.strides) != len(fi.shape) || fi.shape.TotalSize() == 0 {
		return nil, false
	}
	for _, t := range fi.track {
		if t != 0 {
			return nil, false
		}
	}
	return fi.AP, true
}

// copyDenseStrided is the equivalent of storage.CopyIter for iterators that are simple enough to not be needed.
// If ok is false, nothing has been copied. The iterators are not advanced.
func copyDenseStrided(dst, src DenseTensor, diter, siter Iterator) (copied int, ok bool) {
	dap, ok := stridedAP(diter)
	if !ok {
		return 0, false
	}
	sap, ok := stridedAP(siter)
	if !ok || !dap.shape.Eq(sap.shape) {
		return 0, false
	}
	if len(dap.shape) != len(sap.shape) {
		return 0, false // a vector is equal to a matrix with one row or one column
	}
	// copying runs is only the same as copying element by element if the memory is disjoint
	if overlaps(dst, src) {
		return 0, false
	}

	typ := dst.rtype()
	size := int(typ.Size())
	last := len(dap.shape) - 1
	if dap.strides[last] == 1 && sap.strides[last] == 1 {
		return copyRuns(typ, dst.hdr().Raw, src.hdr().Raw, dap, sap), true
	}
	if storage.HasPointers(typ) {
		// the loops do not copy pointers in a way that the garbage collector sees, so the iterators are used
		return 0, false
	}

	run := dap.shape[last]
	dstride, sstride := dap.strides[last], sap.strides[last]
	switch size {
	case 1:
		d, s := dst.hdr().Uint8s(), src.hdr().Uint8s()
		eachRun(dap, sap, func(di, si int) {
			for i := 0; i < run; i++ {
				d[di] = s[si]
				di += dstride
				si += sstride
			}
		})
	case 2:
		d, s := dst.hdr().Uint16s(), src.hdr().Uint16s()
		eachRun(dap, sap, func(di, si int) {
			for i := 0; i < run; i++ {
				d[di] = s[si]
				di += dstride
				si += sstride
			}
		})
	case 4:
		d, s := dst.hdr().Uint32s(), src.hdr().Uint32s()
		eachRun(dap, sap, func(di, si int) {
			for i := 0; i < run; i++ {
				d[di] = s[si]
				di += dstride
				si += sstride
			}
		})
	case 8:
		d, s := dst.hdr().Uint64s(), src.hdr().Uint64s()
		eachRun(dap, sap, func(di, si int) {
			for i := 0; i < run; i++ {
				d[di] = s[si]
				di += dstride
				si += sstride
			}
		})
	case 16:
		if typ.Kind() != reflect.Complex128 {
			return 0, false
		}
		d, s := dst.hdr().Complex128s(), src.hdr().Complex128s()
		eachRun(dap, sap, func(di, si int) {
			for i := 0; i < run; i++ {
				d[di] = s[si]
				di += dstride
				si += sstride
			}
		})
	default:
		// there is no loop for elements of this size, so the iterators are used
		return 0, false
	}
	return dap.shape.TotalSize(), true
}

// copyRuns copies data where the elements of the last axis are contiguous in both dst and src.
func copyRuns(typ reflect.Type, dst, src []byte, dap, sap *AP) (copied int) {
	size := int(typ.Size())
	run := dap.shape[len(dap.shape)-1]
	copier := storage.NewCopier(typ)
	eachRun(dap, sap, func(d, s int) {
		copier.Copy(dst[d*size:(d+run)*size], src[s*size:(s+run)*size])
		copied += run
	})
	return copied
}

// eachRun calls fn with the starting indices of every run along the last axis, in row major order of the coordinates.
// Both APs must have the same non-empty shape.
func eachRun(dap, sap *AP, fn func(d, s int)) {
	outer := dap.shape[:len(dap.shape)-1]
	track := make([]int, len(outer))
	var d, s int
	for {
		fn(d, s)

		axis := len(outer) - 1
		for ; axis >= 0; axis-- {
			track[axis]++
			d += dap.strides[axis]
			s += sap.strides[axis]
			if track[axis] < outer[axis] {
				break
			}
			d -= outer[axis] * dap.strides[axis]
			s -= outer[axis] * sap.strides[axis]
			track[axis] = 0
		}
		if axis < 0 {
			return
		}
	}
}

// minFilledRun is the number of contiguous elements from which they are filled together.
const minFilledRun = 8

// fillRuns calls fill with every run of contiguous elements of t, in any order. It returns false without calling it if the
// runs are too short.
func fillRuns(t *Dense, fill func(run array) error) (ok bool, err error) {
	shape, strides := t.Shape(), t.Strides()
	if len(shape) < 2 || len(strides) != len(shape) || shape.TotalSize() == 0 {
		return false, nil
	}
	// the axis with the runs has to be the last one
	ap := AP{shape: append(Shape(nil), shape...), strides: append([]int(nil), strides...)}
	last := len(shape) - 1
	for i, stride := range strides {
		if stride == 1 && shape[i] >= minFilledRun {
			ap.shape[i], ap.shape[last] = ap.shape[last], ap.shape[i]
			ap.strides[i], ap.strides[last] = ap.strides[last], ap.strides[i]
			eachRun(&ap, &ap, func(start, _ int) {
				if err == nil {
					err = fill(t.array.slice(start, start+shape[i]))
				}
			})
			return true, err
		}
	}
	return false, nil
}

// transposeOrder returns the access pattern that visits the elements of a transposed tensor in the order that they have
// in memory once they are moved. It is ap for row major tensors, and ap with its axes reversed for col major tensors.
func transposeOrder(ap *AP) *AP {
	if !ap.o.IsColMajor() {
		return ap
	}
	dims := len(ap.shape)
	shape, strides := make(Shape, dims), make([]int, dims)
	for i := range shape {
		shape[i], strides[i] = ap.shape[dims-1-i], ap.strides[dims-1-i]
	}
	retVal := MakeAP(shape, strides, ap.o.toggleColMajor(), ap.Δ)
	return &retVal
}

// eachPermutedRun splits the work of writing the elements of a tensor contiguously, in the order that a FlatIterator
// over ap visits them, into short runs. For each run, n elements have to be copied from src, src+stride, src+2*stride...
// to dst, dst+1, dst+2...
//
// The last axis of ap and the axis that is contiguous in the source are walked in small tiles,
// so that both reads and writes stay within a few cache lines.
func eachPermutedRun(ap *AP, fn func(dst, src, stride, n int)) {
	shape, strides := ap.shape, ap.strides
	last := len(shape) - 1
	if last < 1 || len(strides) != len(shape) || shape.TotalSize() == 0 {
		it := newFlatIterator(ap)
		var j int
		for i, err := it.Next(); err == nil; i, err = it.Next() {
			fn(j, i, 1, 1)
			j++
		}
		return
	}

	// tiled is the axis that is tiled together with the last axis
	tiled := last - 1
	for i, stride := range strides[:last] {
		if stride == 1 && shape[i] > 1 {
			tiled = i
			break
		}
	}

	dstStrides := make([]int, len(shape))
	for i, acc := last, 1; i >= 0; i-- {
		dstStrides[i] = acc
		acc *= shape[i]
	}

	rows, cols := shape[tiled], shape[last]
	track := make([]int, last)
	var d, s int
	for {
		for r0 := 0; r0 < rows; r0 += transposeBlock {
			r1 := MinInt(r0+transposeBlock, rows)
			for c0 := 0; c0 < cols; c0 += transposeBlock {
				c1 := MinInt(c0+transposeBlock, cols)
				for r := r0; r < r1; r++ {
					fn(d+r*dstStrides[tiled]+c0, s+r*strides[tiled]+c0*strides[last], strides[last], c1-c0)
				}
			}
		}

		axis := last - 1
		for ; axis >= 0; axis-- {
			if axis == tiled {
				continue
			}
			track[axis]++
			d += dstStrides[axis]
			s += strides[axis]
			if track[axis] < shape[axis] {
				break
			}
			d -= shape[axis] * dstStrides[axis]
			s -= shape[axis] * strides[axis]
			track[axis] = 0
		}
		if axis < 0 {
			return
		}
	}
}

func permuteBools(dst, src []bool, ap *AP) {
	eachPermutedRun(ap, func(d, s, stride, n int) {
		row := dst[d : d+n]
		for i := range row {
			row[i] = src[s]
			s += stride
		}
	})
}

func permuteUint8s(dst, src []uint8, ap *AP) {
	eachPermutedRun(ap, func(d, s, stride, n int) {
		row := dst[d : d+n]
		for i := range row {
			row[i] = src[s]
			s += stride
		}
	})
}

func permuteUint16s(dst, src []uint16, ap *AP) {
	eachPermutedRun(ap, func(d, s, stride, n int) {
		row := dst[d : d+n]
		for i := range row {
			row[i] = src[s]
			s += stride
		}
	})
}

func permuteUint32s(dst, src []uint32, ap *AP) {
	eachPermutedRun(ap, func(d, s, stride, n int) {
		row := dst[d : d+n]
		for i := range row {
			row[i] = src[s]
			s += stride
		}
	})
}

func permuteUint64s(dst, src []uint64, ap *AP) {
	eachPermutedRun(ap, func(d, s, stride, n int) {
		row := dst[d : d+n]
		for i := range row {
			row[i] = src[s]
			s += stride
		}
	})
}

func permuteComplex128s(dst, src []complex128, ap *AP) {
	eachPermutedRun(ap, func(d, s, stride, n int) {
		row := dst[d : d+n]
		for i := range row {
			row[i] = src[s]
			s += stride
		}
	})
}

func permuteStrings(dst, src []string, ap *AP) {
	eachPermutedRun(ap, func(d, s, stride, n int) {
		row := dst[d : d+n]
		for i := range row {
			row[i] = src[s]
			s += stride
		}
	})
}
