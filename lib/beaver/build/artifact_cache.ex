defmodule Beaver.Build.ArtifactCache do
  @moduledoc """
  Digest-checked artifacts and atomic publication. JSON caches publish checksums before manifests.
  Incomplete entries are misses; complete entries with bad digests raise. Temporary files are cleaned on failure.
  Publish referenced artifacts before their manifest; renaming a group of files is not a filesystem transaction.
  """
  @doc "Caches portable data by owner/key and revision; callers include every generator dependency."
  def fetch_revision(owner, key, revision, build) do
    key = {owner, key}
    revision = {owner.__info__(:md5), revision}

    case :persistent_term.get(key, nil) do
      {^revision, value} -> value
      _ -> tap(build.(), &:persistent_term.put(key, {revision, &1}))
    end
  end

  @doc "Returns a lowercase SHA-256 hex digest of `bytes`."
  def digest(bytes), do: :crypto.hash(:sha256, bytes) |> Base.encode16(case: :lower)

  @doc """
  Computes a deterministic SHA-256 fingerprint over the compiled BEAM `:md5` digests of `modules`.

  Eliminates manual source-file lists when keying compiler/analysis caches: recompiling any module
  in `modules` automatically invalidates the fingerprint.

  Options:
  - `:extra` - optional arbitrary Elixir term mixed into the hash via deterministic ETF encoding.
  """
  @spec module_fingerprint([module()], keyword()) :: String.t()
  def module_fingerprint(modules, opts \\ []) when is_list(modules) and is_list(opts) do
    entries =
      modules
      |> Enum.uniq()
      |> Enum.sort()
      |> Enum.map(fn mod ->
        Code.ensure_loaded!(mod)
        {mod, mod.module_info(:md5)}
      end)

    payload = {entries, Keyword.get(opts, :extra)}
    payload |> :erlang.term_to_binary([:deterministic]) |> digest()
  end

  @doc """
  Computes a deterministic SHA-256 fingerprint over all modules registered to OTP application `app`.

  Automatically picks up newly added submodules without maintaining manual allowlists.

  Options:
  - `:prefix` - optional module or list of modules restricting the fingerprint to modules under
    those namespace prefixes (e.g. `prefix: MyCompiler.Optimizer`).
  - `:exclude` - optional list of modules to omit.
  - `:extra` - optional arbitrary Elixir term mixed into the hash.
  """
  @spec app_fingerprint(atom(), keyword()) :: String.t()
  def app_fingerprint(app, opts \\ []) when is_atom(app) and is_list(opts) do
    _ = Application.load(app)

    modules =
      case :application.get_key(app, :modules) do
        {:ok, list} when is_list(list) -> list
        _ -> raise ArgumentError, "unable to inspect modules for OTP application #{inspect(app)}"
      end

    prefixes = opts |> Keyword.get(:prefix, []) |> List.wrap() |> Enum.map(&Module.split/1)
    excluded = opts |> Keyword.get(:exclude, []) |> MapSet.new()

    selected =
      modules
      |> Enum.reject(&MapSet.member?(excluded, &1))
      |> filter_by_prefixes(prefixes)

    module_fingerprint(selected, Keyword.take(opts, [:extra]))
  end

  defp filter_by_prefixes(modules, []), do: modules

  defp filter_by_prefixes(modules, prefixes) do
    Enum.filter(modules, fn mod ->
      parts = Module.split(mod)
      Enum.any?(prefixes, &List.starts_with?(parts, &1))
    end)
  end

  @doc """
  Maps JSON inputs through a revisioned analysis cache and returns `{values, newly_built_count}`.

  When `:max_concurrency` > 1 (or via `Beaver.Parallel.default_concurrency/1`), runs cache lookups
  and builds in parallel while preserving original input order.
  """
  def map_json!(items, directory, revision, ready?, build, opts \\ []) do
    pairs =
      Beaver.Parallel.map!(
        items,
        fn item ->
          if ready?.(item) do
            {item, 0}
          else
            path = Path.join(directory, digest([revision, JSON.encode!(item)]))
            {value, hit?} = fetch_json!(path <> ".json", path <> ".sha256", build, [item])
            {value, if(hit?, do: 0, else: 1)}
          end
        end,
        Keyword.put(opts, :tagged, false)
      )

    {values, deltas} = Enum.unzip(pairs)
    {values, Enum.sum(deltas)}
  end

  @doc "Opens a manifest bundle; a present manifest must have a valid checksum."
  def bundle(directory, manifest_name, checksum_name) do
    manifest = Path.join(directory, manifest_name)
    checksum = Path.join(directory, checksum_name)

    %{
      directory: directory,
      manifest: manifest,
      checksum: checksum,
      cached: if(File.regular?(manifest), do: read_json!(manifest, checksum))
    }
  end

  @doc "Verifies a bundle and copies `{relative_path, digest}` artifacts before publishing its manifest."
  def publish_bundle!(bundle, output, manifest, artifacts \\ []) do
    if is_nil(bundle.cached), do: write_json!(bundle.manifest, bundle.checksum, manifest)
    bytes = read_verified!(bundle.manifest, File.read!(bundle.checksum))

    for {name, digest} <- artifacts,
        do: copy_verified!(Path.join(bundle.directory, name), Path.join(output, name), digest)

    write_atomic!(Path.join(output, Path.basename(bundle.checksum)), digest(bytes))
    write_atomic!(Path.join(output, Path.basename(bundle.manifest)), bytes)
  end

  def read_verified!(path, expected) do
    bytes = File.read!(path)
    unless digest(bytes) == expected, do: raise(ArgumentError, "cache digest mismatch: #{path}")
    bytes
  end

  def read_json!(path, checksum), do: path |> read_verified!(File.read!(checksum)) |> JSON.decode!()

  def fetch_json!(path, checksum, build, args \\ []) when is_function(build, length(args)) do
    if File.regular?(path) and File.regular?(checksum) do
      {read_json!(path, checksum), true}
    else
      {write_json!(path, checksum, apply(build, args)), false}
    end
  end

  def write_json!(path, checksum, value) do
    bytes = JSON.encode!(value)
    write_atomic!(checksum, digest(bytes))
    write_atomic!(path, bytes)
    value
  end

  def copy_verified!(source, destination, expected), do: write_atomic!(destination, read_verified!(source, expected))

  def write_atomic!(path, data) do
    bytes = IO.iodata_to_binary(data)

    unless File.read(path) == {:ok, bytes} do
      File.mkdir_p!(Path.dirname(path))
      temporary = "#{path}.tmp-#{System.pid()}-#{System.unique_integer([:positive])}"

      try do
        File.write!(temporary, bytes)
        File.rename!(temporary, path)
      after
        File.rm(temporary)
      end
    end

    path
  end
end
