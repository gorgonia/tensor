package tensor

import (
	"fmt"
	"math"
	"sync"

	"github.com/chewxy/math32"
	"github.com/pkg/errors"
)

// resolveAxis returns the position of an axis. Negative axes count from the end: if dims = 2 and axis = -1, it returns
// the last dimension, which is 1. If there is no such axis, it returns an error.
func resolveAxis(axis int, dims int) (int, error) {
	if axis < -dims || axis >= dims {
		return 0, errors.Errorf(invalidAxis, axis, dims)
	}
	if axis < 0 {
		axis += dims
	}
	return axis, nil
}

// SoftMax performs the softmax operation on the given tensor. Currently it expects the tensor to be a Dense tensor.
// Please make a pull request to support sparse tensors.
//
// The softmax function is defined as :
//	σ(x) = e^x_i / Σ(e^x_i)
func (e StdEng) SoftMax(x Tensor, axis int, opts ...FuncOpt) (retVal Tensor, err error) {
	return e.softMax(x, axis, false, opts...)
}

// SoftMaxB computes gradient of the input `x`, given the `output = SoftMax(x)` and its associated gradient. Currently it expects the tensor to be a Dense tensor.
// Please make a pull request to support sparse tensors.
func (e StdEng) SoftMaxB(output, grad Tensor, axis int, opts ...FuncOpt) (retVal Tensor, err error) {
	return e.softMaxB(output, grad, axis, false, opts...)
}

// LogSoftMax performs softmax but in log space. This provides some amount of numerical stabilization.
// Conceptually it is the same as performing a logarithm after applying the softmax function.
// Currently it expects the tensor to be a Dense tensor.
// Please make a pull request to support sparse tensors.
func (e StdEng) LogSoftMax(x Tensor, axis int, opts ...FuncOpt) (retVal Tensor, err error) {
	return e.softMax(x, axis, true, opts...)
}

// LogSoftMaxB computes the gradient of the input `x`, given the `output = LogSoftmax(x)` and its associated gradient.
// Currently it expects the tensor to be a Dense tensor.
// Please make a pull request to support sparse tensors.
func (e StdEng) LogSoftMaxB(output, grad Tensor, axis int, opts ...FuncOpt) (retVal Tensor, err error) {
	return e.softMaxB(output, grad, axis, true, opts...)
}

func (e StdEng) softMax(x Tensor, axis int, logSoftMax bool, opts ...FuncOpt) (retVal Tensor, err error) {
	if err = checkSoftMax(x, axis); err != nil {
		return nil, err
	}
	return e.viaRowMajor(func(result DenseTensor, operands []DenseTensor) error {
		x := operands[0]
		axis, err := resolveAxis(axis, x.Dims())
		if err != nil {
			return err
		}
		last := axis == x.Dims()-1
		if result.Shape().TotalSize() == 0 {
			return nil
		}

		switch x.Dtype() {
		case Float32:
			if last {
				e.softMaxLastDimF32(result, x, axis, logSoftMax)
			} else {
				e.softMaxInnerDimF32(result, x, axis, logSoftMax)
			}
		case Float64:
			if last {
				e.softMaxLastDimF64(result, x, axis, logSoftMax)
			} else {
				e.softMaxInnerDimF64(result, x, axis, logSoftMax)
			}
		default:
			return fmt.Errorf("type %v not supported", x.Dtype())
		}
		return nil
	}, []Tensor{x}, opts...)
}

// checkSoftMax checks the operands before the reuse tensor is changed.
func checkSoftMax(x Tensor, axis int) error {
	if _, err := resolveAxis(axis, x.Dims()); err != nil {
		return err
	}
	if err := typeclassCheck(x.Dtype(), floatTypes); err != nil {
		return fmt.Errorf("type %v not supported", x.Dtype())
	}
	return nil
}

func (e StdEng) softMaxB(output, grad Tensor, axis int, logSoftMax bool, opts ...FuncOpt) (retVal Tensor, err error) {
	if !output.Shape().Eq(grad.Shape()) {
		return nil, fmt.Errorf("output and grad shapes don't match")
	}

	if !output.Dtype().Eq(grad.Dtype()) {
		return nil, fmt.Errorf("output and grad types don't match")
	}
	if err = checkSoftMax(output, axis); err != nil {
		return nil, err
	}

	return e.viaRowMajor(func(result DenseTensor, operands []DenseTensor) error {
		output, grad := operands[0], operands[1]
		axis, err := resolveAxis(axis, output.Dims())
		if err != nil {
			return err
		}
		last := axis == output.Dims()-1
		if result.Shape().TotalSize() == 0 {
			return nil
		}

		switch output.Dtype() {
		case Float32:
			if last {
				e.softMaxBLastDimF32(result, output, grad, axis, logSoftMax)
			} else {
				e.softMaxBInnerDimF32(result, output, grad, axis, logSoftMax)
			}
		case Float64:
			if last {
				e.softMaxBLastDimF64(result, output, grad, axis, logSoftMax)
			} else {
				e.softMaxBInnerDimF64(result, output, grad, axis, logSoftMax)
			}
		default:
			return fmt.Errorf("type %v not supported", output.Dtype())
		}
		return nil
	}, []Tensor{output, grad}, opts...)
}

// viaRowMajor calls fn, which only supports tensors in row major order, with operands of any layout. The result has the
// shape and type of the first operand. It is written to the reuse tensor, added to the increment tensor, written to the
// first operand if the operation is unsafe, or to a new tensor.
func (e StdEng) viaRowMajor(fn func(result DenseTensor, operands []DenseTensor) error, operands []Tensor, opts ...FuncOpt) (retVal Tensor, err error) {
	first := operands[0]
	if first.Dims() == 0 {
		return nil, errors.Errorf(atleastDims, 1)
	}

	// the operands have to be read before the options are handled, because that can change the layout of the reuse tensor
	dest, _ := resultMemory(first, opts...)
	order := first.DataOrder()
	if dest != nil {
		order = dest.DataOrder()
	}
	rowMajor := make([]DenseTensor, len(operands))
	for i, t := range operands {
		if rowMajor[i], err = rowMajorOperand(t, dest); err != nil {
			return nil, err
		}
	}

	reuse, safe, toReuse, incr, _, err := handleFuncOpts(first.Shape(), first.Dtype(), order, true, opts...)
	if err != nil {
		return nil, errors.Wrap(err, "Unable to handle funcOpts")
	}
	if incr {
		result := New(WithShape(first.Shape().Clone()...), Of(first.Dtype()))
		if err = fn(result, rowMajor); err != nil {
			return nil, err
		}
		if retVal, err = e.Add(reuse, result, UseUnsafe()); err != nil {
			return nil, errors.Wrap(err, "Unable to add to the increment tensor")
		}
		return retVal, nil
	}
	switch {
	case toReuse:
	case safe:
		reuse = New(WithShape(first.Shape().Clone()...), Of(first.Dtype()))
	default:
		if reuse, err = getDenseTensor(first); err != nil {
			return nil, err
		}
	}

	result := reuse
	if !isRowMajor(reuse) {
		result = New(WithShape(first.Shape().Clone()...), Of(first.Dtype()))
	}
	if err = fn(result, rowMajor); err != nil {
		return nil, err
	}
	if result != reuse {
		if _, err = copyDenseIter(reuse, result, nil, nil); err != nil {
			return nil, err
		}
	}
	if toReuse {
		clearMask(reuse)
	}
	return reuse, nil
}

func (e StdEng) softMaxLastDimF64(output Tensor, x Tensor, axis int, logSoftMax bool) {
	outputArr := getFloat64s(output)
	xArr := getFloat64s(x)

	xShape := x.Shape()

	outerSize := 1
	dimSize := xShape[axis]
	for i := 0; i < axis; i++ {
		outerSize *= xShape[i]
	}

	var wg sync.WaitGroup
	for ii := 0; ii < outerSize; ii++ {
		wg.Add(1)
		go func(ii int, wg *sync.WaitGroup) {
			maxInput := xArr[ii*dimSize]
			for j := 1; j < dimSize; j++ {
				i := ii*dimSize + j

				if xArr[i] > maxInput {
					maxInput = xArr[i]
				}
			}

			sumExp := float64(0.0)
			for j := 0; j < dimSize; j++ {
				i := ii*dimSize + j
				z := xArr[i] - maxInput
				exp := math.Exp(z)

				if logSoftMax {
					outputArr[i] = z
				} else {
					outputArr[i] = exp
				}

				sumExp += exp
			}

			if !logSoftMax {
				sumExp = 1 / sumExp
			}

			for j := 0; j < dimSize; j++ {
				i := ii*dimSize + j

				if logSoftMax {
					outputArr[i] -= math.Log(sumExp)
				} else {
					outputArr[i] *= sumExp
				}
			}
			wg.Done()
		}(ii, &wg)

	}
	wg.Wait()
}

func (e StdEng) softMaxBLastDimF64(inputGrad, output, grad Tensor, axis int, logSoftMax bool) {
	dx := getFloat64s(inputGrad)
	outputArr := getFloat64s(output)
	gradArr := getFloat64s(grad)

	outputShape := output.Shape()

	outerSize := 1
	dimSize := outputShape[axis]
	for i := 0; i < axis; i++ {
		outerSize *= outputShape[i]
	}

	var wg sync.WaitGroup
	for ii := 0; ii < outerSize; ii++ {
		wg.Add(1)
		if logSoftMax {
			go func(gradArr, dx []float64, ii int, wg *sync.WaitGroup) {
				sum := gradArr[ii*dimSize]
				for j := 1; j < dimSize; j++ {
					i := ii*dimSize + j

					sum += gradArr[i]
				}

				for j := 0; j < dimSize; j++ {
					i := ii*dimSize + j

					dx[i] = gradArr[i] - (math.Exp(outputArr[i]) * sum)
				}
				wg.Done()
			}(gradArr, dx, ii, &wg)

		} else {
			go func(outputArr, gradArr, dx []float64, ii int, wg *sync.WaitGroup) {
				//mul := make([]float64, dimSize)
				var sum float64
				for j := 0; j < dimSize; j++ {
					i := ii*dimSize + j

					//mul[j] = outputArr[i] * gradArr[i]
					sum += outputArr[i] * gradArr[i]
				}

				// sum := mul[0]
				// for j := 1; j < dimSize; j++ {
				// 	sum += mul[j]
				// }

				for j := 0; j < dimSize; j++ {
					i := ii*dimSize + j
					dx[i] = (gradArr[i] - sum) * outputArr[i]
				}
				wg.Done()
			}(outputArr, gradArr, dx, ii, &wg)
		}
	}
	wg.Wait()
}

func (e StdEng) softMaxInnerDimF64(output Tensor, x Tensor, axis int, logSoftmax bool) {
	xShape := x.Shape()

	innerSize, outerSize := 1, 1
	for i := 0; i < axis; i++ {
		outerSize *= xShape[i]
	}

	for i := axis + 1; i < xShape.Dims(); i++ {
		innerSize *= xShape[i]
	}

	dimSize := xShape[axis]
	dimStride := innerSize
	outerStride := dimSize * dimStride

	outputArr := getFloat64s(output)
	xArr := getFloat64s(x)

	var wg sync.WaitGroup
	for ii := 0; ii < innerSize*outerSize; ii++ {
		wg.Add(1)
		go func(ii int, wg *sync.WaitGroup) {
			outerIndex, innerIndex := divmod(ii, innerSize)

			inputPart := xArr[outerIndex*outerStride+innerIndex:]
			outputPart := outputArr[outerIndex*outerStride+innerIndex:]

			maxInput := inputPart[0]
			for j := 1; j < dimSize; j++ {
				i := j * dimStride

				if inputPart[i] > maxInput {
					maxInput = inputPart[i]
				}
			}

			sumExp := 0.0
			for j := 0; j < dimSize; j++ {
				i := j * dimStride

				exp := math.Exp(inputPart[i] - maxInput)

				if !logSoftmax {
					outputPart[i] = exp
				}

				sumExp += exp
			}

			if logSoftmax {
				sumExp = math.Log(sumExp)
			} else {
				sumExp = 1 / sumExp
			}

			for j := 0; j < dimSize; j++ {
				i := j * dimStride

				if logSoftmax {
					outputPart[i] = inputPart[i] - maxInput - sumExp
				} else {
					outputPart[i] *= sumExp
				}
			}
			wg.Done()
		}(ii, &wg)
	}
	wg.Wait()
}

func (e StdEng) softMaxBInnerDimF64(inputGrad, output, grad Tensor, axis int, logSoftmax bool) {
	dxShape := inputGrad.Shape()

	innerSize, outerSize := 1, 1
	for i := 0; i < axis; i++ {
		outerSize *= dxShape[i]
	}

	for i := axis + 1; i < dxShape.Dims(); i++ {
		innerSize *= dxShape[i]
	}

	dimSize := dxShape[axis]
	dimStride := innerSize
	outerStride := dimSize * dimStride

	dxArr := getFloat64s(inputGrad)
	outputArr := getFloat64s(output)
	gradArr := getFloat64s(grad)

	var wg sync.WaitGroup
	for ii := 0; ii < innerSize*outerSize; ii++ {
		wg.Add(1)
		go func(ii int, wg *sync.WaitGroup) {
			outerIndex, innerIndex := divmod(ii, innerSize)

			gradPart := gradArr[outerIndex*outerStride+innerIndex:]
			dxPart := dxArr[outerIndex*outerStride+innerIndex:]
			outputPart := outputArr[outerIndex*outerStride+innerIndex:]

			sum := 0.0
			for j := 0; j < dimSize; j++ {
				i := j * dimStride

				if logSoftmax {
					sum += gradPart[i]
				} else {
					sum += gradPart[i] * outputPart[i]
				}
			}

			for j := 0; j < dimSize; j++ {
				i := j * dimStride

				if logSoftmax {
					dxPart[i] = gradPart[i] - math.Exp(outputPart[i])*sum
				} else {
					dxPart[i] = outputPart[i] * (gradPart[i] - sum)
				}
			}
			wg.Done()
		}(ii, &wg)

	}
	wg.Wait()
}

func (e StdEng) softMaxLastDimF32(output Tensor, x Tensor, axis int, logSoftMax bool) {
	outputArr := getFloat32s(output)
	xArr := getFloat32s(x)
	xShape := x.Shape()

	outerSize := 1
	dimSize := xShape[axis]
	for i := 0; i < axis; i++ {
		outerSize *= xShape[i]
	}

	var wg sync.WaitGroup
	for ii := 0; ii < outerSize; ii++ {
		wg.Add(1)
		go func(ii int, wg *sync.WaitGroup) {
			maxInput := xArr[ii*dimSize]
			for j := 1; j < dimSize; j++ {
				i := ii*dimSize + j

				if xArr[i] > maxInput {
					maxInput = xArr[i]
				}
			}

			sumExp := float32(0.0)
			for j := 0; j < dimSize; j++ {
				i := ii*dimSize + j
				z := xArr[i] - maxInput
				exp := math32.Exp(z)

				if logSoftMax {
					outputArr[i] = z
				} else {
					outputArr[i] = exp
				}

				sumExp += exp
			}

			if !logSoftMax {
				sumExp = 1 / sumExp
			}

			for j := 0; j < dimSize; j++ {
				i := ii*dimSize + j

				if logSoftMax {
					outputArr[i] -= math32.Log(sumExp)
				} else {
					outputArr[i] *= sumExp
				}
			}
			wg.Done()
		}(ii, &wg)
	}
	wg.Wait()
}

func (e StdEng) softMaxBLastDimF32(inputGrad, output, grad Tensor, axis int, logSoftMax bool) {
	dx := getFloat32s(inputGrad)
	outputArr := getFloat32s(output)
	gradArr := getFloat32s(grad)

	outputShape := output.Shape()

	outerSize := 1
	dimSize := outputShape[axis]
	for i := 0; i < axis; i++ {
		outerSize *= outputShape[i]
	}

	var wg sync.WaitGroup
	for ii := 0; ii < outerSize; ii++ {
		wg.Add(1)

		if logSoftMax {
			go func(ii int, wg *sync.WaitGroup) {
				sum := gradArr[ii*dimSize]
				for j := 1; j < dimSize; j++ {
					i := ii*dimSize + j

					sum += gradArr[i]
				}

				for j := 0; j < dimSize; j++ {
					i := ii*dimSize + j

					dx[i] = gradArr[i] - (math32.Exp(outputArr[i]) * sum)
				}
				wg.Done()
			}(ii, &wg)
		} else {
			go func(ii int, wg *sync.WaitGroup) {
				//mul := make([]float32, dimSize)
				var sum float32
				for j := 0; j < dimSize; j++ {
					i := ii*dimSize + j

					//mul[j] = outputArr[i] * gradArr[i]
					sum += outputArr[i] * gradArr[i]
				}

				// sum := mul[0]
				// for j := 1; j < dimSize; j++ {
				// 	sum += mul[j]
				// }

				for j := 0; j < dimSize; j++ {
					i := ii*dimSize + j

					dx[i] = (gradArr[i] - sum) * outputArr[i]
				}
				wg.Done()
			}(ii, &wg)
		}
	}
	wg.Wait()
}

func (e StdEng) softMaxInnerDimF32(output Tensor, x Tensor, axis int, logSoftmax bool) {
	xShape := x.Shape()

	innerSize, outerSize := 1, 1
	for i := 0; i < axis; i++ {
		outerSize *= xShape[i]
	}

	for i := axis + 1; i < xShape.Dims(); i++ {
		innerSize *= xShape[i]
	}

	dimSize := xShape[axis]
	dimStride := innerSize
	outerStride := dimSize * dimStride

	outputArr := getFloat32s(output)
	xArr := getFloat32s(x)

	var wg sync.WaitGroup
	for ii := 0; ii < innerSize*outerSize; ii++ {
		wg.Add(1)

		go func(ii int, wg *sync.WaitGroup) {
			outerIndex, innerIndex := divmod(ii, innerSize)

			inputPart := xArr[outerIndex*outerStride+innerIndex:]
			outputPart := outputArr[outerIndex*outerStride+innerIndex:]

			maxInput := inputPart[0]
			for j := 1; j < dimSize; j++ {
				i := j * dimStride

				if inputPart[i] > maxInput {
					maxInput = inputPart[i]
				}
			}

			sumExp := float32(0.0)
			for j := 0; j < dimSize; j++ {
				i := j * dimStride

				exp := math32.Exp(inputPart[i] - maxInput)

				if !logSoftmax {
					outputPart[i] = exp
				}

				sumExp += exp
			}

			if logSoftmax {
				sumExp = math32.Log(sumExp)
			} else {
				sumExp = 1 / sumExp
			}

			for j := 0; j < dimSize; j++ {
				i := j * dimStride

				if logSoftmax {
					outputPart[i] = inputPart[i] - maxInput - sumExp
				} else {
					outputPart[i] *= sumExp
				}
			}
			wg.Done()
		}(ii, &wg)
	}
	wg.Wait()
}

func (e StdEng) softMaxBInnerDimF32(inputGrad, output, grad Tensor, axis int, logSoftmax bool) {
	dxShape := inputGrad.Shape()

	innerSize, outerSize := 1, 1
	for i := 0; i < axis; i++ {
		outerSize *= dxShape[i]
	}

	for i := axis + 1; i < dxShape.Dims(); i++ {
		innerSize *= dxShape[i]
	}

	dimSize := dxShape[axis]
	dimStride := innerSize
	outerStride := dimSize * dimStride

	dxArr := getFloat32s(inputGrad)
	outputArr := getFloat32s(output)
	gradArr := getFloat32s(grad)

	var wg sync.WaitGroup
	for ii := 0; ii < innerSize*outerSize; ii++ {
		wg.Add(1)

		go func(ii int, wg *sync.WaitGroup) {
			outerIndex, innerIndex := divmod(ii, innerSize)

			gradPart := gradArr[outerIndex*outerStride+innerIndex:]
			dxPart := dxArr[outerIndex*outerStride+innerIndex:]
			outputPart := outputArr[outerIndex*outerStride+innerIndex:]

			sum := float32(0.0)
			for j := 0; j < dimSize; j++ {
				i := j * dimStride

				if logSoftmax {
					sum += gradPart[i]
				} else {
					sum += gradPart[i] * outputPart[i]
				}
			}

			for j := 0; j < dimSize; j++ {
				i := j * dimStride

				if logSoftmax {
					dxPart[i] = gradPart[i] - math32.Exp(outputPart[i])*sum
				} else {
					dxPart[i] = outputPart[i] * (gradPart[i] - sum)
				}
			}
			wg.Done()
		}(ii, &wg)
	}
	wg.Wait()
}
