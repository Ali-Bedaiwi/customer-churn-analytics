from pipeline import make_dataset, build_pipeline

def test_dataset_reproducible():
    a = make_dataset(20, seed=1)
    b = make_dataset(20, seed=1)
    assert a.equals(b)

def test_pipeline_predicts():
    df = make_dataset(100)
    X = df.drop(columns="churn")
    y = df["churn"]
    model = build_pipeline()
    model.fit(X, y)
    assert len(model.predict(X.head(5))) == 5
