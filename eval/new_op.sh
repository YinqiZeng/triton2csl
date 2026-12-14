#!/usr/bin/env bash
# Create the eval folder for a new pair: eval/new_op.sh <ID>   e.g. eval/new_op.sh TB-01_softmax
set -e
cd "$(dirname "$0")"
ID=${1:?usage: eval/new_op.sh <ID>}
[[ -e $ID/run.sh ]] && { echo "eval/$ID/run.sh already exists"; exit 1; }
mkdir -p "$ID"
cat > "$ID/run.sh" <<EOF
#!/usr/bin/env bash
# Evaluate the $ID pair only. Options: [-v version] [-c case] [-a arch] [--triton]
exec "\$(dirname "\$0")/../run_op.sh" $ID "\$@"
EOF
chmod +x "$ID/run.sh"
echo "created eval/$ID/run.sh"
