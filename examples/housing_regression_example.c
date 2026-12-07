#define _POSIX_C_SOURCE 200809L

#include "cml.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool parse_number(const char *text, double *value) {
  char *end;
  errno = 0;
  *value = strtod(text, &end);
  return end != text && end[strspn(end, " \t")] == '\0' && errno == 0 &&
         isfinite(*value);
}

static bool parse_uint64(const char *text, uint64_t *result) {
  if (*text < '0' || *text > '9')
    return false;

  char *end;
  errno = 0;
  uintmax_t value = strtoumax(text, &end, 10);
  if (*end != '\0' || errno != 0 || value > UINT64_MAX)
    return false;

  *result = (uint64_t)value;
  return true;
}

static CMLStatus read_house(CMLVector *house, char **args) {
  for (size_t i = 0; i < house->size; ++i) {
    if (!parse_number(args[i], &house->data[i])) {
      fprintf(stderr, "Feature %zu must be a finite number (%s).\n", i + 1,
              args[i]);
      return CML_ERROR_INVALID_ARGUMENT;
    }
  }
  return CML_SUCCESS;
}

/* Split plain CSV fields while preserving empty fields so they can be rejected.
 */
static char *next_csv_field(char **rest) {
  char *field = *rest;
  if (field != NULL) {
    char *comma = strchr(field, ',');
    *rest = comma == NULL ? NULL : comma + 1;
    if (comma != NULL)
      *comma = '\0';
  }
  return field;
}

static bool matches_feature_header(char *fields, const CMLDataset *data) {
  if (data->feature_names == NULL)
    return false;
  for (size_t i = 0; i < data->num_features; ++i) {
    const char *name = next_csv_field(&fields);
    if (name == NULL || data->feature_names[i] == NULL ||
        strcmp(name, data->feature_names[i]) != 0)
      return false;
  }
  return fields == NULL;
}

static CMLStatus read_house_row(const char *path, uint64_t row,
                                const CMLDataset *data, CMLVector *house) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "Could not open prediction CSV %s.\n", path);
    return CML_ERROR_IO;
  }

  char *line = NULL;
  size_t capacity = 0;
  CMLStatus status = CML_ERROR_IO;
  if (getline(&line, &capacity, file) < 0) {
    fprintf(stderr, "Could not read the prediction CSV header in %s.\n", path);
    goto done;
  }
  line[strcspn(line, "\r\n")] = '\0';
  if (!matches_feature_header(line, data)) {
    fprintf(stderr, "Prediction CSV header must match the training feature "
                    "columns in order.\n");
    status = CML_ERROR_INVALID_ARGUMENT;
    goto done;
  }

  for (uint64_t i = 0; i < row; ++i) {
    if (getline(&line, &capacity, file) < 0) {
      if (feof(file)) {
        fprintf(stderr,
                "Row %" PRIu64 " is out of range. %s has %" PRIu64
                " data rows.\n",
                row, path, i);
        status = CML_ERROR_INDEX_OUT_OF_BOUNDS;
      }
      goto done;
    }
  }

  line[strcspn(line, "\r\n")] = '\0';
  char *fields = line;
  for (size_t i = 0; i < house->size; ++i) {
    const char *field = next_csv_field(&fields);
    if (field == NULL || !parse_number(field, &house->data[i])) {
      fprintf(stderr, "Row %" PRIu64 ", column %s requires a finite number.\n",
              row, data->feature_names[i]);
      status = CML_ERROR_INVALID_ARGUMENT;
      goto done;
    }
  }
  if (fields != NULL) {
    fprintf(stderr, "Row %" PRIu64 " has extra columns. Expected %zu.\n", row,
            house->size);
    status = CML_ERROR_INVALID_DIMENSION;
    goto done;
  }
  status = CML_SUCCESS;

done:
  free(line);
  fclose(file);
  return status;
}

int main(int argc, char **argv) {
  if (argc < 5) {
    fprintf(stderr,
            "Usage: %s TRAIN_CSV TRAIN_RATIO TEST_RATIO SEED "
            "[FEATURE ... | --predict-row PREDICTION_CSV ROW]\n",
            argv[0]);
    return EXIT_FAILURE;
  }

  double train_ratio, test_ratio;
  uint64_t seed;
  if (!parse_number(argv[2], &train_ratio) || train_ratio <= 0.0 ||
      !parse_number(argv[3], &test_ratio) || test_ratio <= 0.0 ||
      !cml_is_close(train_ratio + test_ratio, 1.0, 1e-5)) {
    fprintf(stderr,
            "Provide positive train and test ratios that add up to 1.\n");
    return EXIT_FAILURE;
  }
  if (!parse_uint64(argv[4], &seed)) {
    fprintf(stderr, "Provide a seed from 0 to %" PRIu64 ".\n", UINT64_MAX);
    return EXIT_FAILURE;
  }

  const char *prediction_csv = NULL;
  uint64_t prediction_row = 0;
  if (argc > 5 && strcmp(argv[5], "--predict-row") == 0) {
    if (argc != 8 || !parse_uint64(argv[7], &prediction_row) ||
        prediction_row == 0) {
      fprintf(stderr, "Use --predict-row PREDICTION_CSV ROW with a row number "
                      "starting at 1.\n");
      return EXIT_FAILURE;
    }
    prediction_csv = argv[6];
  }

  CMLDataset *data = NULL, *train = NULL, *test = NULL;
  CMLLinearRegression *model = NULL;
  CMLVector *predictions = NULL, *house = NULL;

  /* The header names the features, and the last column is the price. */
  const char *step = "Load CSV";
  CMLStatus status = cml_dataset_from_csv(argv[1], true, -1, &data);
  if (status != CML_SUCCESS) {
    fprintf(stderr, "CSV file: %s\n", argv[1]);
    goto done;
  }

  size_t feature_args = (size_t)(argc - 5);
  if (feature_args > 0) {
    step = "Read house features";
    if (prediction_csv == NULL && feature_args != data->num_features) {
      fprintf(stderr, "Expected %zu house features in CSV column order.\n",
              data->num_features);
      status = CML_ERROR_INVALID_DIMENSION;
      goto done;
    }
    house = cml_vector_create(data->num_features);
    if (house == NULL) {
      status = CML_ERROR_OUT_OF_MEMORY;
    } else if (prediction_csv != NULL) {
      status = read_house_row(prediction_csv, prediction_row, data, house);
    } else {
      status = read_house(house, argv + 5);
    }
    if (status != CML_SUCCESS)
      goto done;
  }

  step = "Split dataset";
  status = cml_dataset_split(data, train_ratio, test_ratio, 0.0, true, seed,
                             &train, &test, NULL);
  if (status != CML_SUCCESS)
    goto done;
  if (train->num_samples == 0 || test->num_samples == 0) {
    fprintf(stderr,
            "Adjust the ratios so both splits have at least one row.\n");
    status = CML_ERROR_INVALID_DIMENSION;
    goto done;
  }

  step = "Fit model";
  /* Fit the coefficients using only the training features and prices. */
  model = cml_linear_regression_create(train->num_features);
  status = model == NULL ? CML_ERROR_OUT_OF_MEMORY
                         : cml_linear_regression_fit(model, train->X, train->y);
  if (status != CML_SUCCESS)
    goto done;

  step = "Evaluate on test data";
  predictions = cml_vector_create(test->num_samples);
  status =
      predictions == NULL
          ? CML_ERROR_OUT_OF_MEMORY
          : cml_linear_regression_predict_batch(model, test->X, predictions);
  CMLRegressionMetrics metrics;
  if (status == CML_SUCCESS)
    status = cml_regression_metrics(test->y, predictions, &metrics);
  if (status != CML_SUCCESS)
    goto done;

  printf("Fitted linear regression with %zu features on %zu training rows "
         "(seed %" PRIu64 ").\n",
         train->num_features, train->num_samples, seed);
  printf("Held-out test results (%zu rows)\n", metrics.samples);
  printf("  MAE:  $%.2f\n  RMSE: $%.2f\n  R^2:  %.4f\n", metrics.mae,
         metrics.rmse, metrics.r_squared);

  if (house != NULL) {
    step = "Predict price for supplied house";
    double price;
    status = cml_linear_regression_predict(model, house, &price);
    if (status == CML_SUCCESS) {
      if (prediction_csv != NULL)
        printf("Estimated price for row %" PRIu64 ": $%.2f\n", prediction_row,
               price);
      else
        printf("Estimated price for supplied house: $%.2f\n", price);
    }
  } else {
    printf("Example test prediction: $%.2f (actual $%.2f)\n",
           predictions->data[0], test->y->data[0]);
  }

done:
  if (status != CML_SUCCESS)
    fprintf(stderr, "%s failed (%s).\n", step, cml_status_string(status));
  cml_vector_destroy(house);
  cml_vector_destroy(predictions);
  cml_linear_regression_destroy(model);
  cml_dataset_destroy(test);
  cml_dataset_destroy(train);
  cml_dataset_destroy(data);
  return status == CML_SUCCESS ? EXIT_SUCCESS : EXIT_FAILURE;
}
