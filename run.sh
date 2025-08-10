DATASET=$1
TASK_NAME=$2
MODEL_NAME=$3
GRAPH_CONSTRUCTION_NAME=$4
CONFIG_PATH=$5
USE_DFS=$6
USE_FA=$7
USE_RETRIEVAL=$8


DATASET_PATH=datasets/$DATASET
WORKSPACE=_workspace/$DATASET
RETRIEVAL_PATH=retrieval/$DATASET

mkdir -p $WORKSPACE

if [ $USE_FA == "true" ]; then
    $SUFFIX=-with-fa
else
    $SUFFIX=
fi


python -m srp.main download $DATASET

if [ $USE_DFS == "true" ]; then
    python -m srp.main preprocess $DATASET_PATH transform $WORKSPACE/pre-dfs -c configs/transform/pre-dfs.yaml
    python -m srp.main preprocess $WORKSPACE/pre-dfs dfs $WORKSPACE/dfs -c configs/dfs/dfs$SUFFIX.yaml
    python -m srp.main preprocess $WORKSPACE/dfs transform $WORKSPACE/post-dfs -c configs/transform/post-dfs$SUFFIX.yaml
    NEXT_DATASET_PATH=$WORKSPACE/post-dfs
else
    python -m srp.main preprocess $DATASET_PATH transform $WORKSPACE/processed
    NEXT_DATASET_PATH=$WORKSPACE/processed
fi

if [ $USE_RETRIEVAL == "true" ]; then
    K=$(python -c "import yaml, sys; f = open('$CONFIG_PATH'); sys.stdout.write(yaml.safe_load(f)['K'])")
    python -m srp.main preprocess $DATASET_PATH transform $WORKSPACE/pre-retrieval -c configs/transform/pre-retrieval.yaml
    python -m srp.retrieval --index $DATASET -c configs/retrieval/retrieval.yaml --insert 1 --data-path $WORKSPACE/pre-retrieval --output-path $RETRIEVAL_PATH
    python -m srp.dummy --data-path $NEXT_DATASET_PATH --retrieval-path $RETRIEVAL_PATH --K $K --output-path $WORKSPACE/dummy
    python -m srp.main preprocess $WORKSPACE/dummy transform $WORKSPACE/processed-dummy -c configs/transform/fill_timestamp.yaml
    NEXT_DATASET_PATH=$WORKSPACE/processed-dummy
else
    NEXT_DATASET_PATH=$WORKSPACE/processed
fi

python -m srp.main construct-graph $WORKSPACE/processed-dummy $GRAPH_CONSTRUCTION_NAME $WORKSPACE/$DATASET-$GRAPH_CONSTRUCTION_NAME
python -m srp.main fit-gml $WORKSPACE/$DATASET-$GRAPH_CONSTRUCTION_NAME $TASK_NAME $MODEL_NAME -c $CONFIG_PATH



