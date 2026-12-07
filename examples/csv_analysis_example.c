#include "cml.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static bool parse_ratio(const char *text, double *ratio) {
  char *end;
  errno = 0;
  *ratio = strtod(text, &end);
  return end != text && *end == '\0' && errno == 0 && isfinite(*ratio) &&
         *ratio >= 0.0 && *ratio <= 1.0;
}

static bool parse_seed(const char *text, uint64_t *seed) {
  if (*text < '0' || *text > '9')
    return false;

  char *end;
  errno = 0;
  uintmax_t value = strtoumax(text, &end, 10);
  if (*end != '\0' || errno != 0 || value > UINT64_MAX)
    return false;

  *seed = (uint64_t)value;
  return true;
}

static CMLStatus describe_column(const char *name, const CMLVector *values) {
  double mean, median, min, max, stddev;
  CMLStatus status = cml_stat_mean(values, &mean);
  if (status == CML_SUCCESS)
    status = cml_stat_median(values, &median);
  if (status == CML_SUCCESS)
    status = cml_stat_min_max(values, &min, &max);
  if (status == CML_SUCCESS)
    status = cml_stat_stddev(values, 0, &stddev);
  if (status == CML_SUCCESS) {
    if (!isfinite(mean) || !isfinite(median) || !isfinite(stddev))
      return CML_ERROR_NUMERICAL;
    printf("%-16s %12.6g %12.6g %12.6g %12.6g %12.6g\n", name, mean, median,
           min, max, stddev);
  }
  return status;
}

static CMLStatus describe_data(const CMLDataset *data) {
  if (data->feature_names == NULL || data->target_name == NULL)
    return CML_ERROR_IO;

  size_t feature_nonfinite, target_nonfinite;
  CMLStatus status =
      cml_prep_matrix_count_nonfinite(data->X, &feature_nonfinite);
  if (status == CML_SUCCESS)
    status = cml_prep_count_nonfinite(data->y, &target_nonfinite);
  if (status != CML_SUCCESS)
    return status;
  if (feature_nonfinite != 0 || target_nonfinite != 0) {
    fprintf(stderr, "Non-finite values in CSV: %zu feature, %zu target\n",
            feature_nonfinite, target_nonfinite);
    return CML_ERROR_NUMERICAL;
  }

  CMLVector *column = cml_vector_create(data->num_samples);
  if (column == NULL)
    return CML_ERROR_OUT_OF_MEMORY;

  printf("Raw data: %zu rows, %zu features\n", data->num_samples,
         data->num_features);
  printf("%-16s %12s %12s %12s %12s %12s\n", "Column", "Mean", "Median", "Min",
         "Max", "Std Dev");
  for (size_t i = 0; i < data->num_features && status == CML_SUCCESS; ++i) {
    status = cml_matrix_get_col(data->X, i, column);
    if (status == CML_SUCCESS) {
      const char *name = data->feature_names[i];
      status = describe_column(name == NULL ? "(unnamed)" : name, column);
    }
  }
  if (status == CML_SUCCESS)
    status = describe_column(data->target_name, data->y);

  cml_vector_destroy(column);
  return status;
}

static CMLStatus describe_split(const char *name, const CMLDataset *split) {
  double target_mean;
  CMLStatus status = cml_stat_mean(split->y, &target_mean);
  if (status == CML_SUCCESS)
    printf("%-12s %zu rows, target mean %.6g\n", name, split->num_samples,
           target_mean);
  return status;
}

int main(int argc, char **argv) {
  if (argc != 5 && argc != 6) {
    fprintf(stderr,
            "Usage: %s CSV TRAIN_RATIO TEST_RATIO [VALIDATION_RATIO] SEED\n",
            argv[0]);
    return EXIT_FAILURE;
  }

  double train_ratio, test_ratio, validation_ratio = 0.0;
  uint64_t seed;
  if (!parse_ratio(argv[2], &train_ratio) || train_ratio <= 0.0 ||
      !parse_ratio(argv[3], &test_ratio) || test_ratio <= 0.0 ||
      (argc == 6 && !parse_ratio(argv[4], &validation_ratio)) ||
      !cml_is_close(train_ratio + test_ratio + validation_ratio, 1.0, 1e-5)) {
    fprintf(stderr, "Provide split ratios that sum to 1 with positive training "
                    "and test shares.\n");
    return EXIT_FAILURE;
  }
  if (!parse_seed(argv[argc - 1], &seed)) {
    fprintf(stderr, "Provide a seed from 0 to %" PRIu64 ".\n", UINT64_MAX);
    return EXIT_FAILURE;
  }

  CMLDataset *data = NULL, *train = NULL, *test = NULL, *validation = NULL;
  /* Read the header and use the last column as the prediction target. */
  CMLStatus status = cml_dataset_from_csv(argv[1], true, -1, &data);
  if (status != CML_SUCCESS) {
    fprintf(stderr, "Could not load %s (%s)\n", argv[1],
            cml_status_string(status));
    return EXIT_FAILURE;
  }

  /* The split shuffles whole rows, keeping features and targets aligned. */
  status = cml_dataset_split(data, train_ratio, test_ratio, validation_ratio,
                             true, seed, &train, &test, &validation);
  if (status == CML_SUCCESS &&
      (train->num_samples == 0 || test->num_samples == 0 ||
       (validation_ratio > 0.0 && validation == NULL))) {
    fprintf(stderr, "The split leaves a requested partition empty. Use more "
                    "rows or adjust the ratios.\n");
    status = CML_ERROR_INVALID_DIMENSION;
  }
  if (status == CML_SUCCESS)
    status = describe_data(data);
  if (status == CML_SUCCESS) {
    printf("\nShuffled split (seed %" PRIu64 ", target %s)\n", seed,
           data->target_name);
    status = describe_split("Training", train);
  }
  if (status == CML_SUCCESS)
    status = describe_split("Test", test);
  if (status == CML_SUCCESS && validation != NULL)
    status = describe_split("Validation", validation);

  cml_dataset_destroy(validation);
  cml_dataset_destroy(test);
  cml_dataset_destroy(train);
  cml_dataset_destroy(data);

  if (status != CML_SUCCESS)
    fprintf(stderr, "Analysis failed (%s)\n", cml_status_string(status));
  return status == CML_SUCCESS ? EXIT_SUCCESS : EXIT_FAILURE;
}
