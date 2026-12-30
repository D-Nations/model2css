"""Change a trained scikit-learn model to a Graph."""
import numpy as np

from .graph import Category, Graph, Number, Unsupported, tensor

TIE = 1e-9  # Averages of trees are often equal, but not in the last digits.


def threshold(t):
    """scikit-learn changes x to float32 before it calculates x <= t. This number, a little
    less than half of the distance to the next float32, gives the same result for
    a browser that uses float64 and for a browser that uses float32."""
    low = np.float32(t)
    if low > t:
        low = np.nextafter(low, np.float32(-np.inf))
    return float(low) + 0.49 * (float(np.nextafter(low, np.float32(np.inf))) - float(low))


class Importer:
    def __init__(self, digits=None):
        self.g, self.digits = Graph(), digits

    # Preprocessing. x is an array of nodes, or of ("category", input number).

    def transform(self, step, x):
        g, name = self.g, type(step).__name__
        if step is None or step == "passthrough" or name == "FunctionTransformer" and step.func is None:
            return x
        if name == "Pipeline":
            for _, s in step.steps:
                x = self.transform(s, x)
            return x
        if name == "ColumnTransformer":
            parts = []
            for key, s, columns in step.transformers_:
                if isinstance(s, str) and s == "drop":
                    continue
                parts.append(self.transform(s, x[self.columns(step, columns, len(x))]))
            return np.concatenate(parts)
        if name == "OneHotEncoder":
            return self.one_hot(step, x)
        self.numeric(x, name)
        n = len(x)
        if name == "StandardScaler":
            scale = np.ones(n) if step.scale_ is None else step.scale_
            mean = np.zeros(n) if step.mean_ is None else step.mean_
            return tensor([g.linear([v], [1 / s], -m / s) for v, m, s in zip(x, mean, scale)], (n,))
        if name == "MinMaxScaler":
            x = [g.linear([v], [s], m) for v, s, m in zip(x, step.scale_, step.min_)]
            if step.clip:
                low, high = step.feature_range
                x = [g.min([g.const(high), g.max([g.const(low), v])]) for v in x]
            return tensor(x, (n,))
        if name == "SimpleImputer" and not step.add_indicator and len(step.statistics_) == n:
            return x  # An input on a page always has a value.
        raise Unsupported(f"The scikit-learn step {name} is not supported.")

    def columns(self, step, columns, n):
        if isinstance(columns, slice):
            if any(isinstance(v, str) for v in (columns.start, columns.stop)):
                raise Unsupported("A ColumnTransformer with a slice of column names is not supported.")
            return np.arange(n)[columns]
        columns = np.atleast_1d(columns)
        if columns.dtype == bool:
            return np.flatnonzero(columns)
        if columns.dtype.kind in "iu":
            return columns % n
        names = list(step.feature_names_in_)
        return np.array([names.index(c) for c in columns], int)

    def one_hot(self, step, x):
        g, out = self.g, []
        if step.drop_idx_ is not None:
            raise Unsupported("OneHotEncoder with drop is not supported.")
        if getattr(step, "infrequent_categories_", None) is not None and any(
                c is not None for c in step.infrequent_categories_):
            raise Unsupported("OneHotEncoder with infrequent categories is not supported.")
        for n, choices in zip(x, step.categories_):
            op, args = g.nodes[n]
            if op != "input":
                raise Unsupported("OneHotEncoder must read an input of the model directly.")
            i = args[0]
            if isinstance(g.inputs[i], Category) and g.inputs[i].choices != choices.tolist():
                raise Unsupported(f"Two encoders use different choices for the input {g.inputs[i].name}.")
            g.inputs[i] = Category(g.inputs[i].name, choices.tolist())
            # 1 if the input is k, and 0 if it is a different integer.
            out += [g.relu(g.linear([g.max([g.linear([n], [1], -k), g.linear([n], [-1], k)])], [-1], 1))
                    for k in range(len(choices))]
        return tensor(out, (len(out),))

    def numeric(self, x, name):
        for n in x:
            op, args = self.g.nodes[n]
            if op == "input" and isinstance(self.g.inputs[args[0]], Category):
                raise Unsupported(f"{name} cannot read the category {self.g.inputs[args[0]].name}. "
                                  "Put a OneHotEncoder before it.")

    # Trees

    def tree(self, tree, x):
        """Gives [(node that is 1 in this leaf and 0 in all others, leaf number)]."""
        g, leaves = self.g, []
        stack = [(0, None)]
        while stack:
            i, here = stack.pop()
            left, right = tree.children_left[i], tree.children_right[i]
            if left == -1:
                leaves.append((g.const(1) if here is None else here, i))
                continue
            yes = g.le(x[tree.feature[i]], threshold(tree.threshold[i]))
            if here is None:
                a, b = yes, g.linear([yes], [-1], 1)
            else:
                a = g.mul(here, yes)
                b = g.linear([here, a], [1, -1])
            stack += [(right, b), (left, a)]
        return leaves

    def forest(self, trees, x, scale, base):
        """The sum of the trees. trees: [(tree, values of its nodes (nodes, outputs), first output)]"""
        terms = [([], []) for _ in base]
        for tree, values, first in trees:
            for node, leaf in self.tree(tree, x):
                for k, v in enumerate(values[leaf]):
                    if v:
                        terms[first + k][0].append(node)
                        terms[first + k][1].append(v * scale)
        return [self.g.linear(n, w, b) for (n, w), b in zip(terms, base)]

    # Models

    def model(self, m, x):
        g, name = self.g, type(m).__name__
        self.numeric(x, name)
        classes = getattr(m, "classes_", None)
        if classes is not None and (isinstance(classes, list) or np.ndim(classes) != 1):
            raise Unsupported("A classifier with more than one output is not supported.")

        if name in ("DecisionTreeClassifier", "ExtraTreeClassifier", "RandomForestClassifier", "ExtraTreesClassifier"):
            trees = getattr(m, "estimators_", [m])
            parts = []
            for t in trees:
                v = t.tree_.value[:, 0, :]
                parts.append((t.tree_, v / v.sum(axis=1, keepdims=True), 0))
            p = self.forest(parts, x, 1 / len(trees), np.zeros(len(classes)))
            return g.classify(p, classes=classes, tolerance=TIE)
        if name in ("DecisionTreeRegressor", "ExtraTreeRegressor", "RandomForestRegressor", "ExtraTreesRegressor"):
            trees = getattr(m, "estimators_", [m])
            parts = [(t.tree_, t.tree_.value[:, :, 0], 0) for t in trees]
            return g.predict(self.forest(parts, x, 1 / len(trees), np.zeros(m.n_outputs_)))
        if name in ("GradientBoostingClassifier", "GradientBoostingRegressor"):
            if m.init is not None and m.init != "zero":
                raise Unsupported("GradientBoosting with an init model is not supported.")
            if name.endswith("Classifier") and m.loss != "log_loss":
                raise Unsupported(f"GradientBoostingClassifier with loss={m.loss!r} is not supported.")
            parts = [(t.tree_, t.tree_.value[:, 0, :], k) for row in m.estimators_ for k, t in enumerate(row)]
            base = m._raw_predict_init(np.zeros((1, m.n_features_in_), np.float32))[0]
            s = self.forest(parts, x, m.learning_rate, base)
            return g.predict(s) if name.endswith("Regressor") else self.scores(s, classes)
        if name in ("MLPClassifier", "MLPRegressor"):
            activation = {"relu": g.relu, "tanh": g.tanh, "logistic": g.sigmoid, "identity": lambda a: a}[m.activation]
            for i, (w, b) in enumerate(zip(m.coefs_, m.intercepts_)):
                x = g.matmul(x, w, b, self.digits)
                if i < len(m.coefs_) - 1:
                    x = tensor([activation(n) for n in x], x.shape)
            if name == "MLPRegressor":
                if m.out_activation_ != "identity":
                    raise Unsupported(f"MLPRegressor with the output {m.out_activation_} is not supported.")
                return g.predict(x)
            if m.out_activation_ == "logistic" and len(x) > 1:
                raise Unsupported("A classifier with more than one label is not supported.")
            return self.scores(x, classes)
        if name in ("LogisticRegression", "LogisticRegressionCV"):
            if getattr(m, "multi_class", None) == "ovr" and len(classes) > 2:
                raise Unsupported("LogisticRegression with multi_class='ovr' is not supported.")
            return self.scores(g.matmul(x, m.coef_.T, m.intercept_, self.digits), classes)
        if name in ("LinearRegression", "Ridge", "RidgeCV", "Lasso", "LassoCV", "ElasticNet", "ElasticNetCV",
                    "LinearSVR", "SGDRegressor", "HuberRegressor", "BayesianRidge"):
            return g.predict(g.matmul(x, np.atleast_2d(m.coef_).T, m.intercept_, self.digits))
        if name in ("LinearSVC", "RidgeClassifier", "Perceptron"):
            s = list(g.matmul(x, np.atleast_2d(m.coef_).T, m.intercept_, self.digits))
            if len(s) == 1:  # The score is for the second class.
                s = [g.linear([s[0]], [-1]), s[0]]
            g.classify(s, probabilities=[], classes=classes)
            return g.predict(s)
        raise Unsupported(f"The scikit-learn model {name} is not supported.")

    def scores(self, s, classes):
        """One score with a sigmoid for two classes, or one score for each class with softmax."""
        g, s = self.g, list(s)
        if len(s) > 1:
            return g.classify(s, g.softmax(s), classes)
        p = g.sigmoid(s[0])
        g.classify([g.const(0), s[0]], [g.linear([p], [-1], 1), p], classes)


def from_sklearn(model, digits=None):
    imp = Importer(digits)
    n = getattr(model, "n_features_in_", None)
    if n is None:
        raise Unsupported("The scikit-learn model is not trained.")
    names = getattr(model, "feature_names_in_", [f"x{i}" for i in range(n)])
    imp.g.inputs = [Number(str(s)) for s in names]
    x = imp.g.add_inputs(n)
    if type(model).__name__ == "Pipeline":
        for _, step in model.steps[:-1]:
            x = imp.transform(step, x)
        model = model.steps[-1][1]
    imp.model(model, x)
    return imp.g
