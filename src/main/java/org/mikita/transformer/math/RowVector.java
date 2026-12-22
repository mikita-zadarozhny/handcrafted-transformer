package org.mikita.transformer.math;

import java.math.BigDecimal;

public final class RowVector extends Vector<RowVector> {

    private RowVector(BigDecimal[] values) {
        super(values);
    }

    public static RowVector of(BigDecimal[] values) {
        return new RowVector(values);
    }

    public static RowVector zeros(int dimensions) {
        return new RowVector(createZeroArray(dimensions));
    }

    @Override
    protected RowVector create(BigDecimal[] values) {
        return new RowVector(values);
    }

    public ColumnVector transpose() {
        return ColumnVector.of(values);
    }

    public BigDecimal multiply(ColumnVector columnVector) {
        if(dimensions != columnVector.dimensions) {
            throw new IllegalArgumentException("Cannot dot product for two vectors with different dimensionality.");
        }

        BigDecimal result = BigDecimal.ZERO;

        for (int i = 0; i < dimensions; i++) {
            BigDecimal multiplicationPart = values[i].multiply(columnVector.values[i]);
            result = result.add(multiplicationPart);
        }

        return result;
    }

    public RowVector add(RowVector rowVector) {
        if(dimensions != rowVector.dimensions) {
            throw new IllegalArgumentException("Cannot sum two vectors with different dimensionality.");
        }

        BigDecimal[] result = new BigDecimal[dimensions];

        for (int i = 0; i < dimensions; i++) {
            result[i] = values[i].add(rowVector.values[i]);
        }

        return create(result);
    }
}
