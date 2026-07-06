import abc

import numpy as np
import torch
from sklearn.base import TransformerMixin
from sklearn.utils import check_array
from sklearn.utils.validation import check_is_fitted


class BaseFeatureLibrary(TransformerMixin):
    def __init__(self, **kwargs):
        pass

    @abc.abstractmethod
    def fit(self, X, y=None):
        raise NotImplementedError

    @abc.abstractmethod
    def transform(self, X):
        raise NotImplementedError

    @abc.abstractmethod
    def get_feature_names(self, input_features=None):
        raise NotImplementedError

    def __add__(self, other):
        return ConcatLibrary([self, other])

    @property
    def size(self):
        check_is_fitted(self)
        return self.n_output_features_


class ConcatLibrary(BaseFeatureLibrary):
    def __init__(self, libraries: list):
        super(ConcatLibrary, self).__init__()
        self.libraries_ = libraries

    def fit(self, X, y=None):
        _, n_features = check_array(X).shape
        self.n_input_features_ = n_features

        # First fit all libs provided below
        fitted_libs = [lib.fit(X, y) for lib in self.libraries_]

        # Calculate the sum of output features
        self.n_output_features_ = sum([lib.n_output_features_ for lib in fitted_libs])

        # Save fitted libs
        self.libraries_ = fitted_libs

        return self

    def transform(self, X):
        for lib in self.libraries_:
            check_is_fitted(lib)
        n_samples = X.shape[0]

        # preallocate matrix
        XP = np.zeros((n_samples, self.n_output_features_))

        current_feat = 0
        for lib in self.libraries_:

            # retrieve num features from lib
            lib_n_output_features = lib.n_output_features_

            start_feature_index = current_feat
            end_feature_index = start_feature_index + lib_n_output_features

            XP[:, start_feature_index:end_feature_index] = lib.transform(X)

            current_feat += lib_n_output_features

        return XP

    def transform_torch(self, X):
        for lib in self.libraries_:
            check_is_fitted(lib)
        n_samples = X.shape[0]

        # preallocate matrix
        XP = torch.zeros((n_samples, self.n_output_features_))

        current_feat = 0
        for lib in self.libraries_:

            # retrieve num features from lib
            lib_n_output_features = lib.n_output_features_

            start_feature_index = current_feat
            end_feature_index = start_feature_index + lib_n_output_features

            XP[:, start_feature_index:end_feature_index] = lib.transform_torch(X)

            current_feat += lib_n_output_features

        return XP

    def get_feature_names(self, input_features=None):
        feature_names = list()
        for lib in self.libraries_:
            lib_feat_names = lib.get_feature_names(input_features)
            feature_names += lib_feat_names
        return feature_names