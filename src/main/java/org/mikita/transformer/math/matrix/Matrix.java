package org.mikita.transformer.math.matrix;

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

    public static Matrix ofSize(int rows, int columns) {
        if (rows <= 0 || columns <= 0) {
            throw new IllegalArgumentException("Matrix dimensions must be positive.");
        }

        BigDecimal[][] zeroedMatrix = new BigDecimal[rows][columns];

        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < columns; c++) {
                zeroedMatrix[r][c] = BigDecimal.ZERO;
            }
        }
        return new Matrix(zeroedMatrix);
    }

    public static Matrix of2dArray(BigDecimal[][] values) {
        Objects.requireNonNull(values, "Matrix cannot be null.");
        if (values.length == 0) {
            throw new IllegalArgumentException("Matrix cannot be empty.");
        }

        int columns = -1;
        BigDecimal[][] copy = null;

        for (int r = 0; r < values.length; r++) {
            if (values[r] == null) {
                throw new IllegalArgumentException("Row %d cannot be null.".formatted(r));
            }
            if (values[r].length == 0) {
                throw new IllegalArgumentException("Matrix rows cannot be empty.");
            }
            if (columns == -1) {
                columns = values[r].length;
                copy = new BigDecimal[values.length][columns];
            } else if (values[r].length != columns) {
                throw new IllegalArgumentException(
                        "Jagged matrix is not allowed: expected %d columns, but row %d has %d."
                                .formatted(columns, r, values[r].length)
                );
            }

            for (int c = 0; c < columns; c++) {
                copy[r][c] = Objects.requireNonNull(
                        values[r][c],
                        "Matrix element at [%d, %d] cannot be null.".formatted(r, c)
                );
            }
        }

        return new Matrix(copy);
    }


    public int getRows() {
        return rows;
    }

    public int getColumns() {
        return columns;
    }

    public BigDecimal get(int row, int column) {
        return values[row][column];
    }

    public Matrix scale(BigDecimal scalar) {
        Objects.requireNonNull(scalar, "Matrix cannot be scaled by null.");

        BigDecimal[][] result = new BigDecimal[rows][columns];

        for(int r = 0; r < rows; r++) {
            for(int c = 0; c < columns; c++) {
                result[r][c] = values[r][c].multiply(scalar);
            }
        }

        return new Matrix(result);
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
        Objects.requireNonNull(other, "Cannot multiply the matrix by null.");

        if(columns != other.rows) {
            throw new IllegalArgumentException(("Matrix with [%d x %d] size cannot be multiplied " +
                    "by a matrix with [%d x %d] size.").formatted(rows, columns, other.rows, other.columns));
        }
    }

    public Matrix add(Matrix other) {
        validateSameDimensions(other, "add", "to");

        BigDecimal[][] result = new BigDecimal[rows][columns];

        for(int r = 0; r < rows; r++) {
            for(int c = 0; c < columns; c++) {
                result[r][c] = values[r][c].add(other.values[r][c]);
            }
        }

        return new Matrix(result);
    }

    public Matrix subtract(Matrix other) {
        validateSameDimensions(other, "subtract", "from");

        BigDecimal[][] result = new BigDecimal[rows][columns];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < columns; c++) {
                result[r][c] = values[r][c].subtract(other.values[r][c]);
            }
        }

        return new Matrix(result);
    }

    private void validateSameDimensions(Matrix other, String action, String preposition) {
        Objects.requireNonNull(other, "Cannot %s null %s the matrix.".formatted(action, preposition));

        if (rows != other.rows || columns != other.columns) {
            throw new IllegalArgumentException(
                    "Cannot %s matrix with [%d x %d] size %s matrix with [%d x %d] size."
                            .formatted(action, other.rows, other.columns, preposition, rows, columns)
            );
        }
    }


    public Matrix transpose() {
        BigDecimal[][] result = new BigDecimal[columns][rows];

        for(int r = 0; r < rows; r++) {
            for(int c = 0; c < columns; c++) {
                result[c][r] = values[r][c];
            }
        }

        return new Matrix(result);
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
