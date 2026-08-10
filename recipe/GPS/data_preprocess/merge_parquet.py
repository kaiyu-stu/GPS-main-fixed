import os
import argparse
import pyarrow.parquet as pq
import pyarrow as pa
import pandas as pd
def merge_parquet_files(input_files, output_file):
    data_frames = []
    for file_path in input_files:
        if not file_path.endswith('.parquet'):
            continue
        table = pq.read_table(file_path)
        df = table.to_pandas()
        data_frames.append(df)
    if data_frames:
        merged_df = pd.concat(data_frames, ignore_index=True)
        table = pa.Table.from_pandas(merged_df)
        pq.write_table(table, output_file)
        print(f"Merged {len(data_frames)} files into {output_file}")
    else:
        print("No parquet files found to merge.")
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge Parquet files from multiple directories into a single Parquet file.")
    parser.add_argument('--input_files', nargs='+', required=True, help="List of Parquet files to merge.")
    parser.add_argument('--output_file', required=True, help="Output Parquet file path.")
    
    args = parser.parse_args()

    if not os.path.exists(os.path.dirname(args.output_file)):
        os.makedirs(os.path.dirname(args.output_file))
    
    merge_parquet_files(args.input_files, args.output_file)