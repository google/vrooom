// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::fs;
use std::path::Path;

fn extract_cranelift_version(lock_text: &str) -> Option<String> {
    let mut in_pkg = false;
    for line in lock_text.lines() {
        let trimmed = line.trim();
        if trimmed == "[[package]]" {
            in_pkg = false;
        } else if trimmed == r#"name = "cranelift-codegen""# {
            in_pkg = true;
        } else if in_pkg {
            if let Some(rest) = trimmed.strip_prefix("version = \"") {
                if let Some(ver) = rest.strip_suffix('"') {
                    return Some(ver.to_string());
                }
            }
        }
    }
    None
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=Cargo.toml");
    let lock_path = Path::new("../../Cargo.lock");
    if lock_path.exists() {
        println!("cargo:rerun-if-changed=../../Cargo.lock");
    }
    let ver = fs::read_to_string(lock_path)
        .ok()
        .and_then(|txt| extract_cranelift_version(&txt))
        .unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=VROOOM_CRANELIFT_VERSION={ver}");
}
