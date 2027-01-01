package tensor

import (
	"sync"
	"sync/atomic"

	"gorgonia.org/tensor/internal/storage"
)

const (
	minParallelTranspose = 1 << 15 // the number of elements from which it is worth using more than one goroutine
	minTransposeChunk    = 16      // the elements of a cache line, so that goroutines don't read the same ones
)

// transposeDirect returns a transposed copy of t, by moving the elements to their new place in one pass. Dense.SafeT and
// Dense.Transpose do that by copying the elements three times. It returns false if they have to be used, because t is not a plain
// tensor in row major order, or its elements don't have 4 or 8 bytes.
func transposeDirect(t *Dense, axes []int) (*Dense, bool) {
	size := t.t.Size()
	if !t.IsNativelyAccessible() || t.IsMasked() || t.o.IsColMajor() || !isRowMajor(t) || !t.old.IsZero() || t.Dims() < 2 || t.Size() == 0 ||
		(size != 4 && size != 8) || storage.HasPointers(t.t.Type) {
		return nil, false
	}
	e, ok := t.e.(StdEng)
	if !ok {
		return nil, false
	}
	ap, _, err := t.AP.T(axes...)
	if err != nil {
		return nil, false // also if there is nothing to transpose
	}
	retVal := New(Of(t.t), WithShape(ap.shape.Clone()...), WithEngine(t.e))
	if size == 4 {
		permuteInParallel(e.procs(), retVal.hdr().Uint32s(), t.hdr().Uint32s(), &ap, permuteUint32s)
	} else {
		permuteInParallel(e.procs(), retVal.hdr().Uint64s(), t.hdr().Uint64s(), &ap, permuteUint64s)
	}
	return retVal, true
}

// permuteInParallel calls permute with up to procs goroutines, for parts of the result that are contiguous, which are ranges of one of the first axes.
func permuteInParallel[T any](procs int, dst, src []T, ap *AP, permute func(dst, src []T, ap *AP)) {
	if procs == 1 || len(dst) < minParallelTranspose {
		permute(dst, src, ap)
		return
	}

	// the axis to cut is the first one that yields enough parts, but the last axis stays whole
	shape, strides := ap.shape, ap.strides
	axis, outer := 0, 1
	for axis < len(shape)-2 && outer*shape[axis] < 4*procs {
		outer *= shape[axis]
		axis++
	}
	chunk := max(minTransposeChunk, shape[axis]*outer/(4*procs))
	chunks := (shape[axis] + chunk - 1) / chunk
	inner := ProdInts(shape[axis+1:])

	var next atomic.Int64
	work := func() {
		for {
			i := int(next.Add(1)) - 1
			if i >= outer*chunks {
				return
			}
			from := i % chunks * chunk
			to := min(from+chunk, shape[axis])
			srcStart := from * strides[axis]
			for a, rest := axis-1, i/chunks; a >= 0; a-- {
				srcStart += rest % shape[a] * strides[a]
				rest /= shape[a]
			}
			partShape := append(Shape{to - from}, shape[axis+1:]...)
			part := MakeAP(partShape, strides[axis:], ap.o, ap.Δ)
			dstStart := (i/chunks*shape[axis] + from) * inner
			permute(dst[dstStart:dstStart+(to-from)*inner], src[srcStart:], &part)
		}
	}
	var wg sync.WaitGroup
	for w := 1; w < min(procs, outer*chunks); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			work()
		}()
	}
	work()
	wg.Wait()
}
