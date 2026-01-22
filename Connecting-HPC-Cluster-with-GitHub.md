## Pull your repository onto the cluster

When you have created a repository on GitHub, you can pull that repo onto your local folder (e.g.`HOME`) within your HPC Cluster by pulling the repo files using the terminal:

`$ git pull <https://github.com/username/myrepository.git>`

After downloading the repo, go to your git repository file on the cluster

`$ cd myrepository`

Now configure for once your username and user email address:

`$ git config --global user.name="YOUR_NAME"`
`$ git config --global user.email "YOUR_EMAIL"`

Inside the repository you can add, create or edit new files locally. After this simply 

`$ git add new_folder/new_file`
`$ git commit -m "Added new file"`

When you are done with changes, you can push your changes.

`$ git push`

That was it.