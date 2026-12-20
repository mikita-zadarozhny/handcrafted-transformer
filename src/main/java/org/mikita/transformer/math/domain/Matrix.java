package org.mikita.transformer.math.domain;

import java.math.BigDecimal;
import java.util.Arrays;
import java.util.Objects;

public class Matrix {

    private final int rows;
    private final int columns;
    private final BigDecimal[][] values;

    private Matrix(BigDecimal[][] values) {
        this.rows = values.length;
        this.columns = values[0].length;
        this.values = values;
    }

    public static Matrix of2dArray(BigDecimal[][] values) {
        if (values == null || values.length == 0 || values[0] == null || values[0].length == 0) {
            throw new IllegalArgumentException("Matrix cannot be null or empty.");
        }

        int columns = values[0].length;
        BigDecimal[][] copy = new BigDecimal[values.length][columns];

        for (int r = 0; r < values.length; r++) {
            if (values[r] == null || values[r].length != columns) {
                throw new IllegalArgumentException("All rows must be non-null and have the same length.");
            }
            for (int c = 0; c < columns; c++) {
                if (values[r][c] == null) {
                    throw new IllegalArgumentException("Matrix elements cannot be null.");
                }
                copy[r][c] = values[r][c];
            }
        }

        return new Matrix(copy);
    }

    public BigDecimal get(int row, int column) {
        return values[row][column];
    }

    public void set(int row, int column, BigDecimal value) {
        if (value == null) {
            throw new IllegalArgumentException("Matrix element cannot be null.");
        }
        this.values[row][column] = value;
    }

    public Matrix multiply(Matrix other) {
        validateMultiplication(other);

        int resultRows = rows;
        int resultColumns = other.columns;
        BigDecimal[][] result = new BigDecimal[resultRows][resultColumns];

        for(int r = 0; r < resultRows; r++) {
            for(int c = 0; c < resultColumns; c++) {
                BigDecimal sum = BigDecimal.ZERO;
                for(int i = 0; i < columns; i++) {
                    sum = sum.add(values[r][i].multiply(other.values[i][c]));
                }
                result[r][c] = sum;
            }
        }

        return new Matrix(result);
    }

    private void validateMultiplication(Matrix other) {
        if(other == null) {
            throw new NullPointerException("Cannot multiply the matrix by null.");
        }

        if(columns != other.rows) {
            throw new IllegalArgumentException(("Matrix with [%d x %d] size cannot by multiplied " +
                    "by a matrix with [%d x %d] size.").formatted(rows, columns, other.rows, other.columns));
        }
    }

    @Override
    public boolean equals(Object o) {
        if (!(o instanceof Matrix matrix)) return false;
        return rows == matrix.rows && columns == matrix.columns && Objects.deepEquals(values, matrix.values);
    }

    @Override
    public int hashCode() {
        return Objects.hash(rows, columns, Arrays.deepHashCode(values));
    }
}
